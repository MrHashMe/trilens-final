"""Comprehensive H11 realistic instructor input gauntlet for TriLens `predict` / `assess`."""

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import needs_release, rows

from trilens.data import zeek
from trilens.data.dataset import classes
from trilens.data.zeek import InputError, read_zeek, split_rejects, write_zeek
from trilens.pipeline.demo import assess, run_predict
from trilens.pipeline.rules import format_rule_hit, load_rules, match
from trilens.pipeline.triage import Scorer, Thresholds, load_thresholds
from trilens.pipeline.verdict import Provenance, Verdict

ROOT = Path(__file__).resolve().parents[1]
PROV = Provenance(config_hash="gauntlet", git_sha="gauntlet")


def _load_converter():
    spec = importlib.util.spec_from_file_location(
        "convert_conn_labeled_mod", ROOT / "tools" / "convert_conn_labeled.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["convert_conn_labeled_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


class _GauntletScorer:
    """Fast deterministic scorer used for schema/parser/routing gauntlet checks."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.rules = load_rules()
        self.cache: dict[str, float] = {}
        self.n_classes = len(classes(cfg))

    def provenance(self, _):
        return PROV

    def conn_logits(self, ws):
        out = np.zeros((len(ws), self.n_classes), dtype=np.float32)
        for i in range(len(ws)):
            n_ev = int(ws.meta["n_events"][i])
            peers = int(ws.meta["distinct_resp_h"][i])
            if n_ev >= 40 and peers >= 10:
                out[i, 1] = 5.0  # scanning-like
            else:
                out[i, 0] = 4.0  # quiet normal
        return out

    def string_scores(self, per_window: list[list[str]]) -> np.ndarray:
        return np.full(len(per_window), np.nan, dtype=np.float64)

    def rule_hits(self, ws) -> list[list[str]]:
        return [
            [format_rule_hit(r) for r in match(self.rules, list(s or []), h)]
            for s, h in ws.meta.select("strings", "orig_h").iter_rows()
        ]


def _th() -> Thresholds:
    return Thresholds(
        temperature=1.0,
        theta=0.5,
        tau_m=0.8,
        tau_s=0.95,
        budget=0.02,
        string_extra_budget=0.005,
        validation={},
        provenance={},
    )


def _patch_fast_predict(monkeypatch) -> None:
    monkeypatch.setattr("trilens.pipeline.demo.Scorer", _GauntletScorer)
    monkeypatch.setattr("trilens.pipeline.demo.load_thresholds", lambda _: _th())
    monkeypatch.setattr("trilens.pipeline.demo._try_load_retriever", lambda _: None)
    monkeypatch.delenv("LOCAL_NETS", raising=False)


def test_gauntlet_corelight_and_security_onion_json_with_extra_columns(tmp_path, cfg, monkeypatch):
    """Corelight flat JSON + Security Onion nested JSON with community_id/_path/_write_ts/vlan parse cleanly."""
    _patch_fast_predict(monkeypatch)

    # 1. Corelight JSON lines with community_id, _path, _write_ts, ISO-8601 ts, and companion dns.json
    d_cl = tmp_path / "corelight_json"
    d_cl.mkdir()
    conn_lines = [
        json.dumps(
            {
                "_path": "conn",
                "_write_ts": "2026-11-24T12:00:05.000000Z",
                "ts": f"2026-11-24T12:00:{10 + i:02d}.123456Z",
                "uid": f"CCL{i}",
                "id.orig_h": "192.168.50.10",
                "id.orig_p": 52000 + i,
                "id.resp_h": "198.51.100.20",
                "id.resp_p": 443,
                "proto": "tcp",
                "service": "ssl",
                "duration": 0.4,
                "orig_bytes": 512,
                "resp_bytes": 4096,
                "conn_state": "SF",
                "local_orig": True,
                "local_resp": False,
                "community_id": f"1:corelightHash{i}=",
                "vlan": 120,
                "orig_l2_addr": "aa:bb:cc:dd:ee:01",
            }
        )
        for i in range(6)
    ]
    (d_cl / "conn.json").write_text("\n".join(conn_lines) + "\n", encoding="utf-8")
    (d_cl / "dns.json").write_text(
        json.dumps(
            {
                "ts": "2026-11-24T12:00:10.123456Z",
                "uid": "CCL0",
                "query": "ehr.clinic.example",
                "qtype": 1,
                "rcode": 0,
                "AA": False,
                "RD": True,
                "RA": True,
                "rejected": False,
                "community_id": "1:corelightHash0=",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    summ_cl = run_predict(d_cl, cfg, out_dir=tmp_path / "out_cl")
    assert summ_cl.inputs[0].local_host_coverage == 1.0
    assert summ_cl.inputs[0].windows[0].verdict == "normal"

    # 2. Security Onion nested `id` JSON + extra columns
    d_so = tmp_path / "security_onion_json"
    d_so.mkdir()
    so_lines = [
        json.dumps(
            {
                "ts": 1_740_000_010.0 + i * 2.0,
                "uid": f"CSO{i}",
                "id": {"orig_h": "10.20.30.40", "orig_p": 45000 + i, "resp_h": "203.0.113.9", "resp_p": 443},
                "proto": "tcp",
                "service": "ssl",
                "duration": 0.3,
                "orig_bytes": 320,
                "resp_bytes": 2048,
                "conn_state": "SF",
                "local_orig": True,
                "local_resp": False,
                "community_id": f"1:soHash{i}=",
                "sensor_name": "so-clinic-01",
            }
        )
        for i in range(5)
    ]
    (d_so / "conn.log").write_text("\n".join(so_lines) + "\n", encoding="utf-8")
    summ_so = run_predict(d_so, cfg, out_dir=tmp_path / "out_so")
    assert summ_so.inputs[0].windows[0].verdict == "normal"
    assert summ_so.inputs[0].windows[0].class_probability is not None


def test_gauntlet_extra_tsv_columns_conn_only_ipv6_and_two_minute_capture(tmp_path, cfg, monkeypatch):
    """TSV with extra community_id column, conn.log-only, IPv6-heavy traffic, and 2-minute capture all score cleanly."""
    _patch_fast_predict(monkeypatch)

    # 1. conn.log-only TSV with extra `community_id` column spanning exactly 2 minutes (120s)
    d_2m = tmp_path / "two_min_conn_only"
    d_2m.mkdir()
    hdr = (
        "#separator \\x09\n"
        "#set_separator\t,\n"
        "#empty_field\t(empty)\n"
        "#unset_field\t-\n"
        "#path\tconn\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\tduration\t"
        "orig_bytes\tresp_bytes\tconn_state\tlocal_orig\tlocal_resp\tcommunity_id\n"
    )
    body = [
        f"{1_740_000_000.0 + i * 10.0:.6f}\tC2M{i}\t192.168.10.21\t{51000 + i}\t198.51.100.5\t443\t"
        f"tcp\tssl\t0.25\t420\t2800\tSF\tT\tF\t1:comm{i}="
        for i in range(12)  # 0..110s (< 2 min inside a single 300s slot)
    ]
    (d_2m / "conn.log").write_text(hdr + "\n".join(body) + "\n", encoding="utf-8")
    assert list(d_2m.iterdir()) == [d_2m / "conn.log"]
    summ_2m = run_predict(d_2m, cfg, out_dir=tmp_path / "out_2m")
    assert len(summ_2m.inputs) == 1 and summ_2m.inputs[0].windows[0].verdict == "normal"
    v_2m = Verdict.model_validate_json(
        (tmp_path / "out_2m" / "verdicts.jsonl").read_text(encoding="utf-8").strip()
    )
    assert v_2m.views is not None and v_2m.views.conn is True and v_2m.views.strings is False

    # 2. IPv6-heavy capture (ULA fd00:: + link-local fe80:: originators)
    d_v6 = tmp_path / "ipv6_heavy"
    df_v6 = pl.concat(
        [
            rows(
                8,
                host="fd00:10:20::15",
                resp_h="2001:4860:4860::8888",
                resp_p=443,
                service="ssl",
                has_http=False,
                http_method=None,
                http_uri=None,
                http_user_agent=None,
                http_status_code=None,
                http_request_body_len=None,
                http_response_body_len=None,
            ),
            rows(
                6,
                host="fe80::1087:c341:7263:ead3",
                resp_h="ff02::1",
                proto="udp",
                resp_p=5353,
                service="dns",
                has_http=False,
                http_method=None,
                http_uri=None,
                http_user_agent=None,
                http_status_code=None,
                http_request_body_len=None,
                http_response_body_len=None,
            ),
        ]
    ).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String))
    write_zeek(df_v6, d_v6)
    summ_v6 = run_predict(d_v6, cfg, out_dir=tmp_path / "out_v6")
    assert summ_v6.inputs[0].local_host_coverage == 1.0
    assert summ_v6.inputs[0].verdicts == 2
    assert all(w.verdict == "normal" for w in summ_v6.inputs[0].windows)


def test_gauntlet_zeek_daily_archive_layout_and_truncated_gz(tmp_path, cfg, monkeypatch):
    """Zeek daily-archive folder (`2026-11-24/conn.*.log.gz`) parses end-to-end; truncated `.gz` returns guidance."""
    _patch_fast_predict(monkeypatch)

    # Verify filename matcher accepts POSIX colon-formatted Zeek daily-archive names even on Windows NTFS
    pat_conn = zeek._log_filename_pattern("conn")
    pat_dns = zeek._log_filename_pattern("dns")
    assert pat_conn.match("conn.00:00:00-01:00:00.log.gz")
    assert pat_conn.match("conn.00_00_00-01_00_00.log.gz")
    assert pat_dns.match("dns.00:00:00-01:00:00.log.gz")

    archive_root = tmp_path / "zeek_archive"
    day_dir = archive_root / "2026-11-24"
    day_dir.mkdir(parents=True)
    shard_name = (
        "conn.00_00_00-01_00_00.log.gz" if sys.platform == "win32" else "conn.00:00:00-01:00:00.log.gz"
    )
    tsv = (
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\tlocal_orig\n"
        "1740000010.0\tCA1\t192.168.10.21\t50001\t198.51.100.1\t443\ttcp\tssl\tT\n"
        "1740000020.0\tCA2\t192.168.10.21\t50002\t198.51.100.2\t443\ttcp\tssl\tT\n"
        "1740000030.0\tCA3\t192.168.10.21\t50003\t198.51.100.3\t443\ttcp\tssl\tT\n"
    )
    (day_dir / shard_name).write_bytes(gzip.compress(tsv.encode("utf-8")))
    summ = run_predict(archive_root, cfg, out_dir=tmp_path / "out_arch")
    assert len(summ.inputs) == 1 and summ.inputs[0].windows[0].verdict == "normal"

    # Truncated .gz file -> cannot_assess (malformed_input) with explicit gzip recovery guidance
    d_trunc = tmp_path / "truncated_gz"
    d_trunc.mkdir()
    full_gz = gzip.compress((tsv * 20).encode("utf-8"))
    (d_trunc / "conn.log.gz").write_bytes(full_gz[: max(24, len(full_gz) // 2)])
    out_trunc = assess(d_trunc, cfg, _GauntletScorer(cfg), _th(), PROV)  # type: ignore[arg-type]
    assert len(out_trunc) == 1
    assert out_trunc[0].verdict == "cannot_assess" and out_trunc[0].reasons == ["malformed_input"]
    assert "gzip" in (out_trunc[0].detail or "").lower() and "gzip -t" in (out_trunc[0].detail or "")


def test_gauntlet_conn_log_labeled_error_and_converter_roundtrip(tmp_path, cfg, monkeypatch):
    """Stratosphere `conn.log.labeled` (3-space & tab & .gz) raises helpful error, then round-trips cleanly."""
    _patch_fast_predict(monkeypatch)
    conv = _load_converter()

    # 1. IoT-23 style 3-space-separated trailing `tunnel_parents   label   detailed-label`
    d_space = tmp_path / "iot23_spaces"
    d_space.mkdir()
    labeled_space = d_space / "conn.log.labeled"
    labeled_space.write_text(
        "#separator \\x09\n"
        "#set_separator\t,\n"
        "#empty_field\t(empty)\n"
        "#unset_field\t-\n"
        "#path\tconn\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\tduration\t"
        "orig_bytes\tresp_bytes\tconn_state\tlocal_orig\tlocal_resp\tmissed_bytes\thistory\t"
        "orig_pkts\torig_ip_bytes\tresp_pkts\tresp_ip_bytes\ttunnel_parents   label   detailed-label\n"
        "#types\ttime\tstring\taddr\tport\taddr\tport\tenum\tstring\tinterval\tcount\tcount\tstring\t"
        "bool\tbool\tcount\tstring\tcount\tcount\tcount\tcount\tset[string]   string   string\n"
        "1740000010.0\tC1\t192.168.10.21\t50001\t198.51.100.1\t443\ttcp\tssl\t0.2\t300\t2000\tSF\tT\tF\t0\tShADadFf\t5\t500\t6\t2240\t(empty)   Benign   -\n"
        "1740000020.0\tC2\t192.168.10.21\t50002\t198.51.100.2\t443\ttcp\tssl\t0.3\t400\t2400\tSF\tT\tF\t0\tShADadFf\t6\t640\t7\t2680\t(empty)   Malicious   PartOfAHorizontalPortScan\n"
        "1740000030.0\tC3\t192.168.10.21\t50003\t198.51.100.3\t443\ttcp\tssl\t0.1\t200\t1200\tSF\tT\tF\t0\tShADadFf\t4\t360\t5\t1400\t-   Malicious   C&C HeartBeat\n"
        "#close\t2026-11-24-12-00-00\n",
        encoding="utf-8",
    )

    # Before conversion: predict/read_zeek returns structured missing_conn_log naming conn.log.labeled + converter
    summ_before = run_predict(d_space, cfg, out_dir=tmp_path / "out_lbl_before")
    w_before = summ_before.inputs[0].windows[0]
    assert w_before.verdict == "cannot_assess" and w_before.reasons == ["missing_conn_log"]
    assert "conn.log.labeled" in (w_before.detail or "")
    assert "tools/convert_conn_labeled.py" in (w_before.detail or "")

    # Run converter -> writes conn.log + conn.labels.json (which zeek.py ignores automatically)
    res = conv.convert_conn_labeled(d_space)
    assert res["n_rows"] == 3
    assert res["label_counts"] == {"Benign": 1, "Malicious": 2}
    assert res["detailed_label_counts"]["PartOfAHorizontalPortScan"] == 1
    assert res["detailed_label_counts"]["C&C HeartBeat"] == 1
    assert (d_space / "conn.log").is_file() and (d_space / "conn.labels.json").is_file()

    kept, rej = split_rejects(read_zeek(d_space, 10_000_000), "converted_space")
    assert rej == {} and kept.height == 3
    summ_after = run_predict(d_space, cfg, out_dir=tmp_path / "out_lbl_after")
    assert summ_after.inputs[0].windows[0].verdict == "normal"

    # 2. Tab-separated + gzipped `conn.log.labeled.gz` round-trip
    d_tab = tmp_path / "ctu_tabs"
    d_tab.mkdir()
    tab_txt = (
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\ttunnel_parents\tlabel\tdetailed-label\n"
        "#types\ttime\tstring\taddr\tport\taddr\tport\tenum\tset[string]\tstring\tstring\n"
        "1740000010.0\tCT1\t192.168.10.30\t51001\t198.51.100.1\t80\ttcp\t-\tBenign\t-\n"
        "1740000020.0\tCT2\t192.168.10.30\t51002\t198.51.100.2\t80\ttcp\t-\tMalicious\tDDoS\n"
    )
    (d_tab / "conn.log.labeled.gz").write_bytes(gzip.compress(tab_txt.encode("utf-8")))
    with pytest.raises(InputError) as exc_gz:
        read_zeek(d_tab, 10_000_000)
    assert exc_gz.value.reason == "missing_conn_log" and "conn.log.labeled.gz" in exc_gz.value.detail
    res_tab = conv.convert_conn_labeled(d_tab / "conn.log.labeled.gz", out_dir=d_tab)
    assert res_tab["n_rows"] == 2 and res_tab["label_counts"] == {"Benign": 1, "Malicious": 1}
    kept_tab, rej_tab = split_rejects(read_zeek(d_tab, 10_000_000), "converted_tab")
    assert rej_tab == {} and kept_tab.height == 2


def test_gauntlet_public_ip_local_orig_false_coverage_and_recovery(tmp_path, cfg, monkeypatch):
    """Public-IP campus capture with local_orig=F emits 0% coverage guidance and recovers cleanly with --local-nets."""
    _patch_fast_predict(monkeypatch)
    d_uwf = tmp_path / "campus_public"
    write_zeek(
        rows(10, host="143.88.24.7", resp_h="8.8.8.8", local_orig=False, local_resp=False).with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        d_uwf,
    )
    summ_no_net = run_predict(d_uwf, cfg, out_dir=tmp_path / "out_uwf_default")
    assert summ_no_net.inputs[0].local_host_coverage == 0.0
    assert summ_no_net.inputs[0].local_net_warning is not None
    w = summ_no_net.inputs[0].windows[0]
    assert w.verdict == "cannot_assess" and w.reasons == ["no_local_hosts"]
    assert "0% local host coverage" in (w.detail or "") and "--local-nets" in (w.detail or "")

    summ_with_net = run_predict(d_uwf, cfg, local_nets="143.88.0.0/16", out_dir=tmp_path / "out_uwf_net")
    assert summ_with_net.inputs[0].local_host_coverage == 1.0
    assert summ_with_net.inputs[0].local_net_warning is None
    assert summ_with_net.inputs[0].windows[0].verdict == "normal"


@needs_release
def test_gauntlet_real_release_quiet_benign_and_obvious_port_scan(tmp_path, cfg):
    """Real shipped release stack scores quiet benign traffic as normal and obvious port scan as malicious/anomalous."""
    th = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    prov = scorer.provenance(cfg.pipeline.thresholds_file)

    # 1. Quiet benign clinic capture -> normal with calibrated class_probability
    quiet_dir = ROOT / "samples" / "demo_synthetic" / "normal_workstation"
    out_quiet = assess(quiet_dir, cfg, scorer, th, prov)
    assert len(out_quiet) == 1
    assert out_quiet[0].verdict == "normal"
    assert out_quiet[0].class_probability is not None and out_quiet[0].class_probability > 0.5
    assert out_quiet[0].review_priority is None and out_quiet[0].rule_evidence is None

    # 2. Obvious TCP port scan (conn.log-only, zero Tier-0 UA signature!) -> escalated (malicious or anomalous)
    d_scan = tmp_path / "obvious_port_scan"
    ports = [21, 22, 23, 25, 53, 80, 110, 135, 139, 143, 389, 443, 445, 3306, 3389, 5432, 8080, 8443]
    scan_rows = pl.concat(
        [
            rows(
                1,
                host="192.168.10.77",
                t0=1_740_000_010.0 + i * 0.4,
                resp_h=f"192.168.10.{10 + (i % 15)}",
                resp_p=ports[i % len(ports)],
                service=None,
                duration=0.002,
                orig_bytes=0,
                resp_bytes=0,
                conn_state="S0" if i % 3 else "REJ",
                local_orig=True,
                local_resp=True,
                orig_pkts=1,
                orig_ip_bytes=60,
                resp_pkts=0 if i % 3 else 1,
                resp_ip_bytes=0 if i % 3 else 40,
                has_http=False,
                http_method=None,
                http_uri=None,
                http_user_agent=None,
                http_status_code=None,
                http_request_body_len=None,
                http_response_body_len=None,
                label=None,
                family=None,
            )
            for i in range(90)
        ]
    )
    write_zeek(scan_rows, d_scan)
    out_scan = assess(d_scan, cfg, scorer, th, prov)
    assert len(out_scan) == 1
    assert out_scan[0].verdict in ("malicious", "anomalous")
    if out_scan[0].verdict == "anomalous":
        assert out_scan[0].review_priority is not None and out_scan[0].class_probability is None
        assert out_scan[0].review_priority < 1.0  # smooth monotonic urgency, never trivially pegged at 1.0
    else:
        assert out_scan[0].class_probability is not None or out_scan[0].rule_evidence is not None


def test_gauntlet_conn_summary_raw_nul_truncated_tail_and_duplicate_uid(tmp_path, cfg, monkeypatch):
    """Regression suite for conn-summary.log, raw NUL byte in TSV http.log (R004), truncated tail, and duplicate uids."""
    _patch_fast_predict(monkeypatch)

    # 1. ZeekControl conn-summary.log alongside valid conn.log -> NOT rejected as unsupported_format
    d_sum = tmp_path / "zeekctl_summary"
    d_sum.mkdir()
    write_zeek(rows(4).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)), d_sum)
    (d_sum / "conn-summary.log").write_text(
        "ZeekControl Connection Summary Report\nTotal: 4\n", encoding="utf-8"
    )
    out_sum = assess(d_sum, cfg, _GauntletScorer(cfg), _th(), PROV)  # type: ignore[arg-type]
    assert len(out_sum) == 1 and out_sum[0].verdict == "normal"
    assert out_sum[0].evidence is not None
    assert any("conn-summary.log" in w for w in out_sum[0].evidence.companion_warnings)

    # 2. Raw \x00 NUL byte in TSV http.log (probe 22b) -> parses cleanly and triggers R004 (NOT dropped!)
    d_nul = tmp_path / "raw_nul_tsv"
    d_nul.mkdir()
    (d_nul / "conn.log").write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\tlocal_orig\n"
        "1740000010.0\tCNUL1\t192.168.10.21\t50001\t192.168.10.5\t80\ttcp\thttp\tT\n"
        "1740000020.0\tCNUL2\t192.168.10.21\t50002\t192.168.10.5\t80\ttcp\thttp\tT\n",
        encoding="utf-8",
    )
    (d_nul / "http.log").write_bytes(
        b"#separator \\x09\n"
        b"#fields\tts\tuid\tmethod\thost\turi\tuser_agent\n"
        b"1740000010.0\tCNUL1\tGET\tportal.local\t/dl?f=../../etc/passwd\x00.png\tMozilla/5.0\n"
        b"1740000020.0\tCNUL2\tGET\tportal.local\t/index.html\tMozilla/5.0\n"
    )
    out_nul = assess(d_nul, cfg, _GauntletScorer(cfg), _th(), PROV)  # type: ignore[arg-type]
    assert len(out_nul) == 1
    assert out_nul[0].verdict == "malicious" and out_nul[0].reasons == ["tier0_rule"]
    assert out_nul[0].evidence is not None and "R004" in out_nul[0].evidence.rule_ids

    # 3. Cut-off trailing final line (TSV & JSON) after >=1 valid rows drops only final line with warning
    d_tail = tmp_path / "truncated_tail"
    d_tail.mkdir()
    (d_tail / "conn.log").write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tlocal_orig\n"
        "1740000010.0\tCT1\t192.168.10.21\t50001\t198.51.100.1\t443\ttcp\tT\n"
        "1740000020.0\tCT2\t192.168.10.21\t50002\t198.51.100.2\t443\ttcp\tT\n"
        "1740000030.0\tCT3\t192.168.10.21\t500",  # mid-write cut-off last line
        encoding="utf-8",
    )
    out_tail = assess(d_tail, cfg, _GauntletScorer(cfg), _th(), PROV)  # type: ignore[arg-type]
    assert len(out_tail) == 1 and out_tail[0].verdict == "normal"
    assert out_tail[0].evidence is not None and out_tail[0].evidence.n_events == 2
    assert any("truncated" in w.lower() for w in out_tail[0].evidence.companion_warnings)

    # 4. Exact duplicate conn records (same uid + 5-tuple + ts) deduplicated so n_events does not double
    d_dup = tmp_path / "dup_uid"
    d_dup.mkdir()
    row_line = "1740000010.0\tCDUP1\t192.168.10.21\t50001\t198.51.100.1\t443\ttcp\tT\n"
    row_line2 = "1740000020.0\tCDUP2\t192.168.10.21\t50002\t198.51.100.1\t443\ttcp\tT\n"
    (d_dup / "conn.log").write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tlocal_orig\n"
        + row_line
        + row_line
        + row_line2
        + row_line2,
        encoding="utf-8",
    )
    out_dup = assess(d_dup, cfg, _GauntletScorer(cfg), _th(), PROV)  # type: ignore[arg-type]
    assert len(out_dup) == 1 and out_dup[0].evidence is not None and out_dup[0].evidence.n_events == 2
    assert any("deduplicated" in w.lower() for w in out_dup[0].evidence.companion_warnings)

    # 5. too_large error includes actionable splitting / rotation guidance
    with pytest.raises(InputError) as exc_lg:
        read_zeek(d_sum, 50)
    assert exc_lg.value.reason == "too_large"
    assert "split" in exc_lg.value.detail.lower() or "rotate" in exc_lg.value.detail.lower()


def test_gauntlet_nested_captures_incomplete_siblings_manifest_and_cli_module(tmp_path, cfg, monkeypatch):
    """Nested captures + parent capture AND incomplete DNS-only sibling are ALL accounted for in manifest.json."""
    import subprocess

    _patch_fast_predict(monkeypatch)

    # 1. Parent capture + nested capture (both have conn.log with distinct hosts) -> BOTH scored!
    nested_root = tmp_path / "nested_tree"
    write_zeek(
        rows(4, host="192.168.10.11").with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        nested_root,
    )
    write_zeek(
        rows(4, host="192.168.10.22").with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        nested_root / "sub_site",
    )
    out_nested = tmp_path / "out_nested"
    summ_n = run_predict(nested_root, cfg, out_dir=out_nested)
    assert len(summ_n.inputs) == 2
    verdicts_n = [
        Verdict.model_validate_json(ln)
        for ln in (out_nested / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert {v.host for v in verdicts_n} == {"192.168.10.11", "192.168.10.22"}
    man_n = json.loads((out_nested / "manifest.json").read_text(encoding="utf-8"))
    assert (
        man_n["inputs_discovered"] == 2 and man_n["inputs_scored"] == 2 and man_n["inputs_cannot_assess"] == 0
    )

    # 2. Valid capture + incomplete DNS-only sibling -> sibling emits explicit cannot_assess naming folder!
    sib_root = tmp_path / "sibling_tree"
    write_zeek(
        rows(4, host="192.168.10.33").with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        sib_root / "sensor_valid",
    )
    dns_only = sib_root / "sensor_dns_only"
    dns_only.mkdir(parents=True)
    (dns_only / "dns.log").write_text(
        "#separator \\x09\n#fields\tts\tuid\tquery\n1740000010.0\tC1\ta.example\n", encoding="utf-8"
    )
    out_sib = tmp_path / "out_sib"
    summ_s = run_predict(sib_root, cfg, out_dir=out_sib)
    assert len(summ_s.inputs) == 2
    by_name = {Path(it.input).name: it for it in summ_s.inputs}
    assert by_name["sensor_valid"].windows[0].verdict == "normal"
    assert by_name["sensor_dns_only"].windows[0].verdict == "cannot_assess"
    assert by_name["sensor_dns_only"].windows[0].reasons == ["missing_conn_log"]
    assert "sensor_dns_only" in (by_name["sensor_dns_only"].windows[0].detail or "")
    man_s = json.loads((out_sib / "manifest.json").read_text(encoding="utf-8"))
    assert (
        man_s["inputs_discovered"] == 2 and man_s["inputs_scored"] == 1 and man_s["inputs_cannot_assess"] == 1
    )

    # 3. Executable module entry points (`python -m trilens.cli` and `python -m trilens`) both work!
    for mod in ("trilens.cli", "trilens"):
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"], capture_output=True, text=True, check=True
        )
        assert "predict" in proc.stdout and "matched-budget" in proc.stdout and "fair-fusion" in proc.stdout


def test_gauntlet_ancestor_companion_empty_sibling_and_duplicate_basenames(tmp_path, cfg, monkeypatch):
    """Edge-case batch enumeration: companion logs in ancestor/root, empty siblings, and duplicate basenames."""
    from trilens.pipeline.demo import _expand_predict_inputs

    _patch_fast_predict(monkeypatch)

    # 1. Parent dir has dns.log without conn.log AND contains a valid nested capture -> BOTH discovered!
    r1 = tmp_path / "edge_ancestor_dns"
    (r1 / "site_a").mkdir(parents=True)
    (r1 / "site_a" / "dns.log").write_text(
        "#separator \\x09\n#fields\tts\tuid\tquery\n1740000010.0\tC1\ta.example\n", encoding="utf-8"
    )
    write_zeek(
        rows(4, host="192.168.10.44").with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        r1 / "site_a" / "nested_valid",
    )
    rel1 = [p.relative_to(r1).as_posix() for p in _expand_predict_inputs(r1)]
    assert rel1 == ["site_a", "site_a/nested_valid"]

    # 2. Root has dns.log without conn.log + nested valid capture -> BOTH root and nested discovered!
    r2 = tmp_path / "edge_root_dns"
    r2.mkdir()
    (r2 / "dns.log").write_text(
        "#separator \\x09\n#fields\tts\tuid\tquery\n1740000010.0\tC1\ta.example\n", encoding="utf-8"
    )
    write_zeek(
        rows(4, host="192.168.10.45").with_columns(
            label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
        ),
        r2 / "nested_valid",
    )
    rel2 = [p.relative_to(r2).as_posix() for p in _expand_predict_inputs(r2)]
    assert rel2 == [".", "nested_valid"]

    # 3. Tree with NO conn.log anywhere: DNS-only sensor + empty leaf sensor -> BOTH accounted for!
    r3 = tmp_path / "edge_no_conn_mixed"
    (r3 / "s1_dns").mkdir(parents=True)
    (r3 / "s1_dns" / "dns.log").write_text(
        "#separator \\x09\n#fields\tts\tuid\tquery\n1740000010.0\tC1\ta.example\n", encoding="utf-8"
    )
    (r3 / "s2_empty").mkdir(parents=True)
    rel3 = [p.relative_to(r3).as_posix() for p in _expand_predict_inputs(r3)]
    assert rel3 == ["s1_dns", "s2_empty"]

    # 4. Duplicate basenames (`bldg_a/sensor` & `bldg_b/sensor`) -> disambiguated in cannot_assess detail!
    r4 = tmp_path / "edge_dup_basenames"
    (r4 / "bldg_a" / "sensor").mkdir(parents=True)
    (r4 / "bldg_a" / "sensor" / "dns.log").write_text(
        "#separator \\x09\n#fields\tts\tuid\tquery\n1740000010.0\tC1\ta.example\n", encoding="utf-8"
    )
    (r4 / "bldg_b" / "sensor").mkdir(parents=True)
    (r4 / "bldg_b" / "sensor" / "dns.log").write_text(
        "#separator \\x09\n#fields\tts\tuid\tquery\n1740000010.0\tC1\tb.example\n", encoding="utf-8"
    )
    out4 = tmp_path / "out_dup_names"
    summ4 = run_predict(r4, cfg, out_dir=out4)
    details = [it.windows[0].detail or "" for it in summ4.inputs]
    assert any("bldg_a/sensor" in d for d in details) and any("bldg_b/sensor" in d for d in details)


@needs_release
def test_cli_lofo_gate_resolves_real_release_manifest_paths(cfg):
    """`trilens lofo-gate` resolves exact safetensors paths from checkpoints/release/manifest.json."""
    from trilens.cli import _resolve_release_lofo_paths

    conn_p, img_p, text_p, tier1_p = _resolve_release_lofo_paths(cfg)
    assert conn_p.is_file() and conn_p.suffix == ".safetensors"
    assert img_p.is_file() and img_p.suffix == ".safetensors"
    assert text_p.exists()
    assert tier1_p is None or (tier1_p.is_file() and tier1_p.suffix == ".safetensors")
