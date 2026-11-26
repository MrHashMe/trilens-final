import csv
import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import needs_data, rows

from trilens.data import zeek
from trilens.data.strings import shape_features
from trilens.data.windows import build_windows, featurise
from trilens.data.zeek import InputError, read_zeek, split_rejects, write_zeek
from trilens.pipeline.demo import assess, contract_rejects
from trilens.pipeline.verdict import Provenance

PROV = Provenance(config_hash="abc", git_sha="def")


def _mixed() -> pl.DataFrame:
    dns = rows(
        3,
        t0=1_600_000_100.0,
        service="dns",
        proto="udp",
        resp_p=53,
        has_http=False,
        http_method=None,
        http_host=None,
        http_uri=None,
        http_user_agent=None,
        http_status_code=None,
        http_request_body_len=None,
        http_response_body_len=None,
        has_dns=True,
        dns_query="example.com",
        dns_qtype=1,
        dns_rcode=0,
        dns_AA=False,
        dns_RD=True,
        dns_RA=True,
        dns_rejected=False,
        local_orig=True,
        local_resp=True,
    )
    ssl = rows(
        2,
        t0=1_600_000_200.0,
        service="ssl",
        resp_p=443,
        has_http=False,
        http_method=None,
        http_host=None,
        http_uri=None,
        http_user_agent=None,
        http_status_code=None,
        http_request_body_len=None,
        http_response_body_len=None,
        has_ssl=True,
        ssl_version="TLSv13",
        ssl_resumed=False,
        ssl_established=True,
        ssl_subject="CN=example.com",
        ssl_server_name="sni.example.com",
        has_weird=True,
        weird_name="bad_TCP_checksum",
        weird_notice=False,
        local_orig=True,
        local_resp=False,
    )
    tabby = rows(
        2,
        t0=1_600_000_300.0,
        http_host="app.example.com",
        http_uri="/a\tb\\c",
        http_user_agent="",
        duration=None,
    )
    return pl.concat([rows(5), dns, ssl, tabby]).with_columns(
        label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)
    )


@pytest.mark.parametrize("fmt", ["tsv", "json"])
def test_write_read_roundtrip(tmp_path, fmt):
    df = _mixed()
    write_zeek(df, tmp_path, fmt)
    back, rej = split_rejects(read_zeek(tmp_path, 10_000_000), "t")
    assert rej == {}
    cols = [c for c in df.columns if c != "uid"]
    a = df.select(cols).sort("ts")
    b = back.select(cols).sort("ts")
    # Zeek has no way to say "empty user agent" vs "(empty)": both read back as null
    a = a.with_columns(
        http_user_agent=pl.when(pl.col("http_user_agent") == "")
        .then(None)
        .otherwise(pl.col("http_user_agent"))
    )
    assert a.equals(b)
    assert "sni.example.com" in back["ssl_server_name"].drop_nulls().to_list()
    assert "app.example.com" in back["http_host"].drop_nulls().to_list()
    assert True in back["local_orig"].drop_nulls().to_list()


def test_companion_empty_header_and_corrupt_logs_degrade_gracefully(tmp_path):
    """Empty, header-only, or corrupt companion logs set has_<log>=False with warning; conn.log still succeeds."""
    df = rows(
        4,
        has_http=False,
        http_method=None,
        http_uri=None,
        http_user_agent=None,
        http_status_code=None,
        http_request_body_len=None,
        http_response_body_len=None,
    ).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String))
    write_zeek(df, tmp_path, "tsv")
    (tmp_path / "http.log").write_text("#separator \\x09\n#fields\tts\tuid\tmethod\n", encoding="utf-8")
    (tmp_path / "dns.log").write_text("", encoding="utf-8")
    (tmp_path / "weird.log").write_bytes(b"\xff\xfeinvalid_utf8_corrupt")
    (tmp_path / "ssl.log").write_text("{broken json line\n", encoding="utf-8")
    back, rej = split_rejects(read_zeek(tmp_path, 10_000_000), "t")
    assert rej == {} and back.height == 4
    assert not back["has_http"].any() and not back["has_dns"].any()
    assert not back["has_weird"].any() and not back["has_ssl"].any()


def test_benign_cloudfront_and_mdns_parse_cleanly(tmp_path):
    """T6 paired control: valid conn.log + dns.log containing CloudFront and mDNS parses losslessly."""
    df = pl.concat(
        [
            rows(
                2,
                t0=1_600_000_000.0,
                service="dns",
                proto="udp",
                resp_p=53,
                has_http=False,
                http_method=None,
                http_uri=None,
                http_user_agent=None,
                http_status_code=None,
                http_request_body_len=None,
                http_response_body_len=None,
                has_dns=True,
                dns_query="d1j5ogajzvcx9c.cloudfront.net",
                dns_qtype=1,
                dns_rcode=0,
                dns_AA=False,
                dns_RD=True,
                dns_RA=True,
                dns_rejected=False,
            ),
            rows(
                2,
                t0=1_600_000_050.0,
                service="dns",
                proto="udp",
                resp_p=5353,
                has_http=False,
                http_method=None,
                http_uri=None,
                http_user_agent=None,
                http_status_code=None,
                http_request_body_len=None,
                http_response_body_len=None,
                has_dns=True,
                dns_query="_ipp._tcp.local",
                dns_qtype=12,
                dns_rcode=0,
                dns_AA=True,
                dns_RD=False,
                dns_RA=False,
                dns_rejected=False,
            ),
        ]
    ).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String))
    write_zeek(df, tmp_path, "tsv")
    back, rej = split_rejects(read_zeek(tmp_path, 10_000_000), "t")
    assert rej == {} and back.height == 4
    assert set(back["dns_query"].drop_nulls().to_list()) == {
        "d1j5ogajzvcx9c.cloudfront.net",
        "_ipp._tcp.local",
    }


def test_streaming_chunked_tsv_large_flood(tmp_path):
    """Chunked Polars streaming reader handles >5,000-row flood logs cleanly."""
    df = rows(5_200, step=0.05).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String))
    write_zeek(df, tmp_path, "tsv")
    back, rej = split_rejects(read_zeek(tmp_path, 50_000_000), "t")
    assert rej == {} and back.height == 5_200


def test_gzip_and_iso_timestamps(tmp_path):
    df = _mixed()
    write_zeek(df, tmp_path, "json")
    lines = (tmp_path / "conn.log").read_text(encoding="utf-8").splitlines()
    iso = []
    for line in lines:
        r = json.loads(line)
        r["ts"] = np.datetime_as_string(np.datetime64(int(r["ts"] * 1e6), "us"), unit="us") + "Z"
        iso.append(json.dumps(r))
    d = tmp_path / "gz"
    d.mkdir()
    with gzip.open(d / "conn.log.gz", "wt", encoding="utf-8") as fh:
        fh.write("\n".join(iso) + "\n")
    back, _ = split_rejects(read_zeek(d, 10_000_000), "t")
    assert back.height == df.height
    assert back["ts"].sort().to_list() == pytest.approx(df["ts"].sort().to_list())


def test_too_large(tmp_path):
    write_zeek(_mixed(), tmp_path)
    with pytest.raises(InputError) as e:
        read_zeek(tmp_path, 100)
    assert e.value.reason == "too_large"


def test_gzip_bomb_capped(tmp_path):
    p = tmp_path / "conn.log.gz"
    with gzip.open(p, "wb") as fh:
        fh.write(b"#separator \\x09\n" + b"x" * 200_000)
    with pytest.raises(InputError) as e:
        read_zeek(p, 50_000)
    assert e.value.reason == "too_large"


def test_gzip_ratio_zip_bomb_guard(tmp_path):
    """High-ratio gzip bomb (< max_bytes, > 100x compression ratio) is rejected as too_large."""
    p = tmp_path / "conn.log.gz"
    with gzip.open(p, "wb") as fh:
        fh.write(b"#separator \\x09\n" + (b"0" * 400_000))
    with pytest.raises(InputError) as e:
        read_zeek(p, 10_000_000)
    assert e.value.reason == "too_large"


def test_malformed_samples_give_structured_reasons(cfg):
    root = Path("samples/malformed")
    expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
    assert len(expected) >= 10
    for name, reason in expected.items():
        out = assess(root / name, cfg, None, None, PROV)  # type: ignore[arg-type]  (fails before scoring)
        assert [v.verdict for v in out] == ["cannot_assess"], name
        assert out[0].reasons == [reason], name
        assert "'NoneType' object" not in (out[0].detail or ""), name  # else the parser let it reach scoring


def test_row_rejects_counted():
    df = rows(3).with_columns(_reject=pl.lit(None, pl.String))
    bad = df.with_columns(_reject=pl.Series(["bad_port", None, None]))
    kept, counts = split_rejects(bad, "t")
    assert kept.height == 2 and counts == {"bad_port": 1}


def test_contract_rejects_rows_the_column_rules_keep(tmp_path, cfg):
    """Rows that pass parse/domain rules but break ConnRecord are dropped and counted; over-length strings truncate."""
    # Direct DataFrame contract_rejects catches all 3 contract violations including un-truncated service
    bad_direct = pl.concat(
        [
            rows(1, service="x" * 100),
            rows(1, t0=1_600_000_100.0, orig_ip_bytes=-5),
            rows(1, t0=1_600_000_200.0, host="x"),
        ]
    )
    big = pl.concat([rows(20_001), bad_direct])  # the bad rows sit in the second 20,000-row slice
    kept, rej = contract_rejects(big, "t")
    assert kept.equals(big.head(20_001)) and rej == {
        "contract_service": 1,
        "contract_orig_ip_bytes": 1,
        "contract_orig_h": 1,
    }
    # Through read_zeek: over-length service truncates safely (R2-H1), while negative ip_bytes & bad orig_h reject
    bad_zeek = pl.concat(
        [
            rows(1, t0=1_600_000_100.0, orig_ip_bytes=-5),
            rows(1, t0=1_600_000_200.0, host="x"),
        ]
    )
    unlabelled = {"label": pl.lit(None, pl.Int8), "family": pl.lit(None, pl.String)}
    write_zeek(
        pl.concat([rows(2, t0=1_600_000_300.0), bad_zeek]).with_columns(**unlabelled), tmp_path / "mixed"
    )
    kept, rej = split_rejects(read_zeek(tmp_path / "mixed", 10_000_000), "t")
    assert kept.height == 4 and rej == {}
    kept, rej = contract_rejects(kept, "t")
    assert kept.height == 2 and rej == {"contract_orig_ip_bytes": 1, "contract_orig_h": 1}
    write_zeek(bad_zeek.with_columns(**unlabelled), tmp_path / "bad")
    out = assess(tmp_path / "bad", cfg, None, None, PROV)  # type: ignore[arg-type]  (fails before scoring)
    assert out[0].reasons == ["no_valid_records"] and "contract_orig_h" in (out[0].detail or "")


def test_featurisation_ignores_uid_and_source(tmp_path, cfg):
    """Same traffic through TON_IoT-style rows (no uid) and native Zeek logs (synthetic uids): identical features."""
    df = pl.concat(
        [rows(4), rows(3, t0=1_600_000_000.0, resp_h="192.168.1.30")]
    )  # timestamp ties across peers
    w1, e1 = build_windows(df, cfg.data)
    write_zeek(df.with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)), tmp_path)
    back, _ = split_rejects(read_zeek(tmp_path, 10_000_000), "t")
    w2, e2 = build_windows(back, cfg.data)
    assert w1["window_id"].to_list() == w2["window_id"].to_list()
    np.testing.assert_array_equal(
        featurise(e1, cfg.data.local_networks), featurise(e2, cfg.data.local_networks)
    )


@needs_data
def test_toniot_csv_line_parity_recorded(cfg):
    q = json.loads((cfg.paths.outputs / "data" / "quality.json").read_text(encoding="utf-8"))
    parity = q["line_parity"]
    assert parity and all(v["newline_rows"] == v["parsed_rows"] for v in parity.values()), parity


def test_toniot_parser_on_snippet(tmp_path):
    header = ",".join(zeek._TON_COLUMNS)
    row = [
        "1554198358",
        "192.168.1.37",
        "4444",
        "192.168.1.193",
        "49178",
        "tcp",
        "-",
        "290.371539",
        "101568",
        "2592",
        "OTH",
        "0",
        "108",
        "108064",
        "31",
        "3832",
        "-",
        "0",
        "0",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "0",
        "0",
        "0",
        "-",
        "-",
        "1",
        "backdoor",
    ]
    p = tmp_path / "t.csv"
    p.write_text("\ufeff" + header + "\n" + ",".join(row) + "\n", encoding="utf-8")
    df, rej = split_rejects(zeek.scan_toniot([p]).collect(), "t")
    assert rej == {} and df.height == 1
    r = df.row(0, named=True)
    assert r["family"] == "backdoor" and r["label"] == 1 and r["service"] is None and r["has_dns"] is False
    assert r["http_status_code"] is None  # TON_IoT writes 0 for absent HTTP fields; nulled
    assert r["local_orig"] is None and r["ssl_server_name"] is None and r["http_host"] is None


def test_write_zeek_does_not_depend_on_input_order(tmp_path):
    df = pl.concat([rows(3, step=0.0), rows(3, host="192.168.1.11", step=0.0)])  # ties in ts
    write_zeek(df, tmp_path / "a")
    write_zeek(df.reverse(), tmp_path / "b")
    for log in ("conn", "http"):
        assert (tmp_path / "a" / f"{log}.log").read_bytes() == (tmp_path / "b" / f"{log}.log").read_bytes()
        assert b"\r" not in (tmp_path / "a" / f"{log}.log").read_bytes()  # LF on every platform


def test_hard_neg_strings_csv_disjoint_and_sized(cfg):
    """Committed hard_neg_strings.csv has 550/125/230 splits (label 0 & 1) with 0 apex or 2-label DNS overlap."""
    p = cfg.strings.hard_neg_file
    assert p.is_file()
    with p.open(encoding="utf-8", newline="") as fh:
        recs = list(csv.DictReader(fh))
    by = {s: [r for r in recs if r["split"] == s] for s in ("train", "val", "test")}
    assert (len(by["train"]), len(by["val"]), len(by["test"])) == (550, 125, 230)
    assert all(r["label"] in ("0", "1") and r["source"] == "hard_neg" for r in recs)
    for sp in ("train", "val", "test"):
        labels = {r["label"] for r in by[sp]}
        assert labels == {"0", "1"}, f"split {sp} missing label class: {labels}"
    texts = [r["text"] for r in recs]
    assert len(texts) == len(set(texts))

    def _dns_last2(t: str) -> str:
        parts = t.removeprefix("[dns] ").rstrip(".").lower().split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else parts[0]

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not ({r["apex_domain"] for r in by[a]} & {r["apex_domain"] for r in by[b]})
        dns_a = {_dns_last2(r["text"]) for r in by[a] if r["text"].startswith("[dns] ")}
        dns_b = {_dns_last2(r["text"]) for r in by[b] if r["text"].startswith("[dns] ")}
        assert not (dns_a & dns_b)

    feats = shape_features(["[dns] example.com", "[tls] CN=a", "[weird] SYN_after_close"])
    assert feats.shape == (3, 11) and np.isfinite(feats).all()


def test_r2_concat_reordered_schema_and_chunk_boundary(tmp_path):
    """R2-C1: mid-file #close + reordered/wider #fields flushes buffer before schema change (zero IP swaps/ShapeError)."""
    tsv = (
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\n"
        "1700000001.0\tC1\t192.168.1.50\t50001\t93.184.216.34\t443\ttcp\n"
        "1700000002.0\tC2\t192.168.1.50\t50002\t93.184.216.34\t443\ttcp\n"
        "#close\t2023-11-14\n"
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.resp_h\tid.resp_p\tid.orig_h\tid.orig_p\tproto\tvlan\n"
        "1700000003.0\tC3\t93.184.216.34\t443\t192.168.1.50\t50003\ttcp\t10\n"
    )
    # Test directly with chunk_rows=2 to exercise chunk-boundary width change
    parsed = zeek._parse_zeek_lines(iter(tsv.splitlines()), "conn.log", chunk_rows=2)
    assert parsed.height == 3
    assert parsed["id.orig_h"].to_list() == ["192.168.1.50", "192.168.1.50", "192.168.1.50"]
    assert parsed["id.resp_h"].to_list() == ["93.184.216.34", "93.184.216.34", "93.184.216.34"]
    p = tmp_path / "conn.log"
    p.write_text(tsv, encoding="utf-8", newline="\n")
    kept, rej = split_rejects(read_zeek(p, 10_000_000), "concat")
    assert rej == {} and kept["orig_h"].to_list() == ["192.168.1.50"] * 3


def test_r2_bom_custom_unset_no_separator_uppercase_proto_and_ms_ts(tmp_path):
    """R2-H4, R2-H6, R2-M1, R2-M6: BOM, #fields-only, custom #unset/#empty, uppercase proto, ms epoch auto-scaling."""
    # TSV with UTF-8 BOM, custom unset/empty, uppercase TCP, ms epoch timestamps
    tsv = (
        "\ufeff#separator \\x09\n"
        "#unset_field\tN/A\n"
        "#empty_field\t(none)\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tduration\tservice\n"
        "1700000001000\tC1\t192.168.1.10\t50000\t198.51.100.1\t443\tTCP\tN/A\t(none)\n"
        "1700000010000\tC2\t192.168.1.10\t50001\t198.51.100.1\t443\tUDP\t1.5\tdns\n"
    )
    d = tmp_path / "bom_custom"
    d.mkdir()
    (d / "conn.log").write_text(tsv, encoding="utf-8", newline="\n")
    kept, rej = split_rejects(read_zeek(d, 10_000_000), "bom_custom")
    assert rej == {} and kept.height == 2
    assert kept["proto"].to_list() == ["tcp", "udp"]
    assert kept["duration"].to_list() == [None, 1.5]
    assert kept["service"].to_list() == [None, "dns"]
    assert kept["ts"].to_list() == [pytest.approx(1700000001.0), pytest.approx(1700000010.0)]

    # #fields-only TSV without #separator + BOM-prefixed JSON
    f_only = tmp_path / "fields_only.log"
    f_only.write_text(
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\n"
        "1700000001.0\tC1\t192.168.1.10\t50000\t198.51.100.1\t80\ttcp\n",
        encoding="utf-8",
    )
    kept2, rej2 = split_rejects(read_zeek(f_only, 10_000_000), "f_only")
    assert rej2 == {} and kept2.height == 1

    bom_json = tmp_path / "bom_json.log"
    bom_json.write_text(
        '\ufeff{"ts": 1700000001.0, "uid": "C1", "id.orig_h": "192.168.1.10", '
        '"id.orig_p": 50000, "id.resp_h": "198.51.100.1", "id.resp_p": 80, "proto": "TCP"}\n',
        encoding="utf-8",
    )
    kept3, rej3 = split_rejects(read_zeek(bom_json, 10_000_000), "bom_json")
    assert rej3 == {} and kept3.height == 1 and kept3["proto"][0] == "tcp"


def test_r2_nan_inf_malformed_headers_dash_uid_colliding_cols_and_truncation(tmp_path):
    """R2-H1, R2-H5, R2-M2, R2-M3, R2-M5, R2-L1: NaN/Inf reject, header InputError, dash-uid, colliding cols, URI truncation."""
    # R2-H5: TSV NaN/Inf rejected cleanly (never passes split_rejects); JSON bare NaN raises InputError
    tsv_nan = tmp_path / "tsv_nan.log"
    tsv_nan.write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tduration\n"
        "1700000001.0\tC1\t192.168.1.10\t50000\t198.51.100.1\t80\ttcp\tNaN\n"
        "Infinity\tC2\t192.168.1.10\t50001\t198.51.100.1\t80\ttcp\t1.0\n"
        "1700000002.0\tC3\t192.168.1.10\t50002\t198.51.100.1\t80\ttcp\t0.5\n",
        encoding="utf-8",
    )
    kept_nan, rej_nan = split_rejects(read_zeek(tsv_nan, 10_000_000), "tsv_nan")
    assert kept_nan.height == 1 and rej_nan == {"unparseable_duration": 1, "unparseable_ts": 1}

    json_nan = tmp_path / "json_nan.log"
    json_nan.write_text('{"ts": Infinity, "id.orig_h": "192.168.1.1"}\n', encoding="utf-8")
    with pytest.raises(zeek.InputError) as exc_j:
        read_zeek(json_nan, 10_000_000)
    assert exc_j.value.reason == "malformed_input"

    # R2-M5: Duplicate #fields & bad #separator raise InputError (not Polars DuplicateError/UnicodeDecodeError)
    for bad_txt in (
        "#separator \\x09\n#fields\tts\tts\tid.orig_h\n1.0\t1.0\t10.0.0.1\n",
        "#separator \\xZZ\n#fields\tts\n1.0\n",
    ):
        with pytest.raises(zeek.InputError) as exc_h:
            zeek._parse_zeek_text(bad_txt, "bad.log")
        assert exc_h.value.reason == "malformed_input"

    # R2-M2 + R2-M3 + R2-H1: dash uid weird never joins; colliding conn has_dns ignored; 9,500-char URI truncated
    d = tmp_path / "combo"
    d.mkdir()
    (d / "conn.log").write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\thas_dns\tdns_query\n"
        "1700000001.0\t-\t192.168.1.50\t50001\t198.51.100.2\t80\ttcp\tBOGUS\tfake.example\n"
        "1700000002.0\tC_HTTP\t192.168.1.50\t50002\t198.51.100.2\t80\ttcp\tBOGUS\tfake.example\n",
        encoding="utf-8",
    )
    (d / "weird.log").write_text(
        "#separator \\x09\n#fields\tts\tuid\tname\tnotice\n1700000001.0\t-\tTCP_christmas_tree_scan\tT\n",
        encoding="utf-8",
    )
    (d / "http.log").write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tmethod\thost\turi\tuser_agent\n"
        f"1700000002.0\tC_HTTP\tGET\texample.com\t/{'A' * 9500}\t{'U' * 2500}\n",
        encoding="utf-8",
    )
    kept_c, rej_c = split_rejects(read_zeek(d, 10_000_000), "combo")
    assert rej_c == {} and kept_c.height == 2
    assert kept_c["has_weird"].to_list() == [False, False]  # dash-uid weird NEVER joined!
    assert kept_c["has_dns"].to_list() == [False, False]  # colliding conn.log has_dns dropped!
    assert len(kept_c["http_uri"][1]) == 8192 and len(kept_c["http_user_agent"][1]) == 2048
    kept_c2, crej = contract_rejects(kept_c, "combo")
    assert crej == {} and kept_c2.height == 2

    # R2-L1: missing path does not leak full parent directory path
    missing_p = tmp_path / "secret_parent_dir" / "nonexistent_capture"
    with pytest.raises(zeek.InputError) as exc_m:
        read_zeek(missing_p, 10_000_000)
    assert "secret_parent_dir" not in exc_m.value.detail and "nonexistent_capture" in exc_m.value.detail


def test_r2_rotated_multi_shard_logs(tmp_path):
    """R2-H3: rotated conn.*.log.gz and dns.*.log.gz shards are all discovered and concatenated."""
    d = tmp_path / "rotated"
    d.mkdir()
    c1 = (
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\n"
        "1700000001.0\tC1\t192.168.1.50\t50001\t198.51.100.1\t53\tudp\n"
    )
    c2 = (
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\n"
        "1700000010.0\tC2\t192.168.1.50\t50002\t198.51.100.2\t53\tudp\n"
    )
    d2 = (
        "#separator \\x09\n"
        "#fields\tts\tuid\tquery\tqtype\trcode\tAA\tRD\tRA\trejected\n"
        "1700000010.0\tC2\trotated-shard-dga.biz\t1\t0\tF\tT\tT\tF\n"
    )
    (d / "conn.00_00_00-01_00_00.log.gz").write_bytes(gzip.compress(c1.encode("utf-8")))
    (d / "conn.01_00_00-02_00_00.log.gz").write_bytes(gzip.compress(c2.encode("utf-8")))
    (d / "dns.01_00_00-02_00_00.log.gz").write_bytes(gzip.compress(d2.encode("utf-8")))
    kept, rej = split_rejects(read_zeek(d, 10_000_000), "rotated")
    assert rej == {} and kept.height == 2
    assert "rotated-shard-dga.biz" in kept["dns_query"].drop_nulls().to_list()


def test_r4_exclude_labels_json_and_accept_set_separator_first(tmp_path):
    """R4-H3 & R4-L1: _find_logs ignores conn.labels.json; TSV starting with #set_separator parses cleanly."""
    d = tmp_path / "labels_collision"
    d.mkdir()
    (d / "conn.log").write_text(
        "#set_separator\t,\n"
        "#empty_field\t(empty)\n"
        "#unset_field\t-\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\n"
        "1700000001.0\tC1\t192.168.1.10\t50000\t198.51.100.1\t443\ttcp\n",
        encoding="utf-8",
    )
    (d / "conn.labels.json").write_text(
        '[{"window_id": "192.168.1.10|1", "group": "normal"}]\n', encoding="utf-8"
    )
    kept, rej = split_rejects(read_zeek(d, 10_000_000), "labels_collision")
    assert rej == {} and kept.height == 1 and kept["orig_h"][0] == "192.168.1.10"


def test_r004_null_byte_uri_tsv_and_json_end_to_end(tmp_path, cfg):
    """R004 catches raw \\x00 (TSV), \\u0000 (JSON), and %00 URIs before display stripping, with 0 benign FPs."""
    from trilens.data.windows import sanitize_display_string
    from trilens.pipeline.rules import load_rules, match

    rules = load_rules()

    # 1. Zeek TSV with \x00 escaped null byte (R2-H2a/b)
    d_tsv = tmp_path / "r2h2_tsv"
    d_tsv.mkdir()
    (d_tsv / "conn.log").write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\n"
        "1700000001.0\tC1\t192.168.1.20\t50001\t198.51.100.10\t80\ttcp\thttp\n",
        encoding="utf-8",
    )
    (d_tsv / "http.log").write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tmethod\thost\turi\tuser_agent\n"
        "1700000001.0\tC1\tGET\tportal.example\t/download?file=../../etc/passwd\\x00.png\tMozilla/5.0\n",
        encoding="utf-8",
    )
    kept_tsv, rej_tsv = split_rejects(read_zeek(d_tsv, 10_000_000), "r2h2_tsv")
    assert rej_tsv == {}
    w_tsv, _ = build_windows(kept_tsv, cfg.data)
    strs_tsv = list(w_tsv["strings"][0])
    assert any("\x00" in s for s in strs_tsv)
    assert [r.id for r in match(rules, strs_tsv, "192.168.1.20")] == ["R004"]
    assert all("\x00" not in sanitize_display_string(s) for s in strs_tsv)

    # 2. Zeek JSON with \u0000 null byte (R2-H2c) + %00 URL-encoded + benign URI control
    d_json = tmp_path / "r2h2_json"
    d_json.mkdir()
    (d_json / "conn.log").write_text(
        json.dumps(
            {
                "ts": 1700000001.0,
                "uid": "C1",
                "id.orig_h": "192.168.1.21",
                "id.orig_p": 50001,
                "id.resp_h": "198.51.100.10",
                "id.resp_p": 80,
                "proto": "tcp",
                "service": "http",
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": 1700000002.0,
                "uid": "C2",
                "id.orig_h": "192.168.1.22",
                "id.orig_p": 50002,
                "id.resp_h": "198.51.100.10",
                "id.resp_p": 80,
                "proto": "tcp",
                "service": "http",
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": 1700000003.0,
                "uid": "C3",
                "id.orig_h": "192.168.1.23",
                "id.orig_p": 50003,
                "id.resp_h": "198.51.100.10",
                "id.resp_p": 80,
                "proto": "tcp",
                "service": "http",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (d_json / "http.log").write_text(
        json.dumps(
            {
                "ts": 1700000001.0,
                "uid": "C1",
                "method": "GET",
                "host": "portal.example",
                "uri": "/api/item\u0000",
                "user_agent": "Mozilla/5.0",
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": 1700000002.0,
                "uid": "C2",
                "method": "GET",
                "host": "portal.example",
                "uri": "/api/item%00.json",
                "user_agent": "Mozilla/5.0",
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": 1700000003.0,
                "uid": "C3",
                "method": "GET",
                "host": "portal.example",
                "uri": "/api/v1/patients?page=100&offset=00",
                "user_agent": "Mozilla/5.0",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    kept_j, rej_j = split_rejects(read_zeek(d_json, 10_000_000), "r2h2_json")
    assert rej_j == {}
    w_j, _ = build_windows(kept_j, cfg.data)
    by_host = {row["orig_h"]: list(row["strings"]) for row in w_j.iter_rows(named=True)}
    assert [r.id for r in match(rules, by_host["192.168.1.21"], "192.168.1.21")] == ["R004"]
    assert [r.id for r in match(rules, by_host["192.168.1.22"], "192.168.1.22")] == ["R004"]
    assert match(rules, by_host["192.168.1.23"], "192.168.1.23") == []


def test_conn_log_labeled_helpful_error_and_nested_json_id(tmp_path):
    """H11: conn.log.labeled raises actionable missing_conn_log pointing to convert_conn_labeled.py; nested JSON id parses."""
    d_lbl = tmp_path / "secret_parent" / "iot23_cap"
    d_lbl.mkdir(parents=True)
    labeled = d_lbl / "conn.log.labeled"
    labeled.write_text(
        "#separator \\x09\n"
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\ttunnel_parents   label   detailed-label\n"
        "1700000001.0\tC1\t192.168.1.10\t50000\t198.51.100.1\t80\ttcp\t(empty)   Benign   -\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError) as exc_dir:
        read_zeek(d_lbl, 10_000_000)
    assert exc_dir.value.reason == "missing_conn_log"
    assert "conn.log.labeled" in exc_dir.value.detail
    assert "uv run python tools/convert_conn_labeled.py" in exc_dir.value.detail
    assert "secret_parent" not in exc_dir.value.detail

    with pytest.raises(InputError) as exc_file:
        read_zeek(labeled, 10_000_000)
    assert exc_file.value.reason == "missing_conn_log"
    assert "conn.log.labeled" in exc_file.value.detail
    assert "tools/convert_conn_labeled.py" in exc_file.value.detail

    # Security Onion / nested JSON id object flattens cleanly to canonical columns
    nested_json = tmp_path / "so_conn.json"
    nested_json.write_text(
        json.dumps(
            {
                "ts": "2026-11-24T12:00:01.250000Z",
                "uid": "CSO1",
                "id": {"orig_h": "192.168.10.21", "orig_p": 51234, "resp_h": "198.51.100.12", "resp_p": 443},
                "proto": "tcp",
                "service": "ssl",
                "community_id": "1:abcd1234",
                "local_orig": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    kept, rej = split_rejects(read_zeek(nested_json, 10_000_000), "so_conn")
    assert rej == {} and kept.height == 1
    assert kept["orig_h"][0] == "192.168.10.21" and kept["resp_p"][0] == 443 and kept["local_orig"][0] is True


def test_pcap_only_folder_says_pcap_is_unsupported(tmp_path):
    """A folder holding only a pcap gets an actionable hint instead of a bare 'no conn.log'."""
    (tmp_path / "capture.pcap").write_bytes(b"\xd4\xc3\xb2\xa1")
    with pytest.raises(InputError) as exc:
        read_zeek(tmp_path, 10_000_000)
    assert exc.value.reason == "missing_conn_log" and "pcap is not supported" in exc.value.detail


def test_single_pcap_and_pcapng_files_report_unsupported_with_zeek_hint(tmp_path):
    """Passing a raw .pcap or .pcapng file directly reports unsupported_format with a Zeek export hint."""
    for fname, magic in (
        ("capture.pcap", b"\xd4\xc3\xb2\xa1\x00\x00"),
        ("capture.pcapng", b"\x0a\x0d\x0d\x0a"),
    ):
        p = tmp_path / fname
        p.write_bytes(magic)
        with pytest.raises(InputError) as exc:
            read_zeek(p, 10_000_000)
        assert exc.value.reason == "unsupported_format"
        assert "pcap is not supported" in exc.value.detail
        assert f"zeek -r {fname}" in exc.value.detail
