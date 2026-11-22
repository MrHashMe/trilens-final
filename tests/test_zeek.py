import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import needs_data, rows

from trilens.data import zeek
from trilens.data.windows import build_windows, featurise
from trilens.data.zeek import InputError, read_zeek, split_rejects, write_zeek
from trilens.pipeline.demo import assess, contract_rejects
from trilens.pipeline.verdict import Provenance

PROV = Provenance(config_hash="abc", git_sha="def")


def _mixed() -> pl.DataFrame:
    dns = rows(3, t0=1_600_000_100.0, service="dns", proto="udp", resp_p=53, has_http=False, http_method=None,
               http_uri=None, http_user_agent=None, http_status_code=None, http_request_body_len=None,
               http_response_body_len=None, has_dns=True, dns_query="example.com", dns_qtype=1, dns_rcode=0,
               dns_AA=False, dns_RD=True, dns_RA=True, dns_rejected=False)
    ssl = rows(2, t0=1_600_000_200.0, service="ssl", resp_p=443, has_http=False, http_method=None, http_uri=None,
               http_user_agent=None, http_status_code=None, http_request_body_len=None, http_response_body_len=None,
               has_ssl=True, ssl_version="TLSv12", ssl_resumed=False, ssl_established=True,
               ssl_subject="CN=example.com", has_weird=True, weird_name="bad_TCP_checksum", weird_notice=False)
    tabby = rows(2, t0=1_600_000_300.0, http_uri="/a\tb\\c", http_user_agent="", duration=None)
    return pl.concat([rows(5), dns, ssl, tabby]).with_columns(label=pl.lit(None, pl.Int8),
                                                              family=pl.lit(None, pl.String))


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
    a = a.with_columns(http_user_agent=pl.when(pl.col("http_user_agent") == "").then(None)
                       .otherwise(pl.col("http_user_agent")))
    assert a.equals(b)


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
    """Rows that pass the parse and domain rules but break ConnRecord are dropped and counted, never raised."""
    bad = pl.concat([rows(1, service="x" * 100), rows(1, t0=1_600_000_100.0, orig_ip_bytes=-5),
                     rows(1, t0=1_600_000_200.0, host="x")])
    unlabelled = {"label": pl.lit(None, pl.Int8), "family": pl.lit(None, pl.String)}
    write_zeek(pl.concat([rows(2, t0=1_600_000_300.0), bad]).with_columns(**unlabelled), tmp_path / "mixed")
    kept, rej = split_rejects(read_zeek(tmp_path / "mixed", 10_000_000), "t")
    assert kept.height == 5 and rej == {}  # the column rules keep all three
    kept, rej = contract_rejects(kept, "t")
    assert kept.height == 2 and rej == {"contract_service": 1, "contract_orig_ip_bytes": 1, "contract_orig_h": 1}
    big = pl.concat([rows(20_001), bad])  # the bad rows sit in the second 20,000-row slice
    kept, rej = contract_rejects(big, "t")
    assert kept.equals(big.head(20_001)) and rej == {"contract_service": 1, "contract_orig_ip_bytes": 1,
                                                     "contract_orig_h": 1}
    write_zeek(bad.with_columns(**unlabelled), tmp_path / "bad")
    out = assess(tmp_path / "bad", cfg, None, None, PROV)  # type: ignore[arg-type]  (fails before scoring)
    assert out[0].reasons == ["no_valid_records"] and "contract_orig_h" in (out[0].detail or "")


def test_featurisation_ignores_uid_and_source(tmp_path, cfg):
    """Same traffic through TON_IoT-style rows (no uid) and native Zeek logs (synthetic uids): identical features."""
    df = pl.concat([rows(4), rows(3, t0=1_600_000_000.0, resp_h="192.168.1.30")])  # timestamp ties across peers
    w1, e1 = build_windows(df, cfg.data)
    write_zeek(df.with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)), tmp_path)
    back, _ = split_rejects(read_zeek(tmp_path, 10_000_000), "t")
    w2, e2 = build_windows(back, cfg.data)
    assert w1["window_id"].to_list() == w2["window_id"].to_list()
    np.testing.assert_array_equal(featurise(e1, cfg.data.local_networks), featurise(e2, cfg.data.local_networks))


@needs_data
def test_toniot_csv_line_parity_recorded(cfg):
    q = json.loads((cfg.paths.outputs / "data" / "quality.json").read_text(encoding="utf-8"))
    parity = q["line_parity"]
    assert parity and all(v["newline_rows"] == v["parsed_rows"] for v in parity.values()), parity


def test_toniot_parser_on_snippet(tmp_path):
    header = ",".join(zeek._TON_COLUMNS)
    row = ["1554198358", "192.168.1.37", "4444", "192.168.1.193", "49178", "tcp", "-", "290.371539", "101568",
           "2592", "OTH", "0", "108", "108064", "31", "3832", "-", "0", "0", "-", "-", "-", "-", "-", "-", "-", "-",
           "-", "-", "-", "-", "0", "0", "0", "-", "-", "1", "backdoor"]
    p = tmp_path / "t.csv"
    p.write_text("\ufeff" + header + "\n" + ",".join(row) + "\n", encoding="utf-8")
    df, rej = split_rejects(zeek.scan_toniot([p]).collect(), "t")
    assert rej == {} and df.height == 1
    r = df.row(0, named=True)
    assert r["family"] == "backdoor" and r["label"] == 1 and r["service"] is None and r["has_dns"] is False
    assert r["http_status_code"] is None  # TON_IoT writes 0 for absent HTTP fields; nulled


def test_write_zeek_does_not_depend_on_input_order(tmp_path):
    df = pl.concat([rows(3, step=0.0), rows(3, host="192.168.1.11", step=0.0)])  # ties in ts
    write_zeek(df, tmp_path / "a")
    write_zeek(df.reverse(), tmp_path / "b")
    for log in ("conn", "http"):
        assert (tmp_path / "a" / f"{log}.log").read_bytes() == (tmp_path / "b" / f"{log}.log").read_bytes()
        assert b"\r" not in (tmp_path / "a" / f"{log}.log").read_bytes()  # LF on every platform
