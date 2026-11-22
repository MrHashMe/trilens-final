"""Adapters into the canonical schema: TON_IoT processed CSV and native Zeek logs (TSV or JSON lines, optionally gzipped).

Every adapter runs the same explicit parse layer (missing markers, typed casts, per-row reject reasons) before
anything reaches the strict contract, so "-" or "(empty)" never meets a strict int field.
"""

import gzip
import hashlib
import io
import json
import re
import zlib
from pathlib import Path
from typing import Literal

import polars as pl
from loguru import logger

from trilens.data.schema import CANONICAL, CONN_STATES, RECORDS

InputReason = Literal["empty_input", "unsupported_format", "malformed_input", "too_large", "missing_conn_log"]
MISSING = ("-", "(empty)", "")
_ESCAPED = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")  # Zeek TSV writes separators and non-printables as \xHH


class InputError(Exception):
    """Raw input that cannot be assessed; carries a reason code for the structured response."""

    def __init__(self, reason: InputReason, detail: str) -> None:
        """Store the reason code and a short human-readable detail."""
        super().__init__(f"{reason}: {detail}")
        self.reason: InputReason = reason
        self.detail = detail


# ---------------------------------------------------------------- parse layer (shared)


def _s(col: str) -> pl.Expr:
    """String column with Zeek/TON_IoT missing markers mapped to null."""
    c = pl.col(col).cast(pl.String)
    return pl.when(c.is_in(MISSING)).then(None).otherwise(c)


def _bad_num(col: str, dtype: type[pl.DataType]) -> pl.Expr:
    """True where a non-missing value fails to parse as the numeric dtype."""
    return _s(col).is_not_null() & _s(col).cast(dtype, strict=False).is_null()


def _bool(col: str) -> pl.Expr:
    c = _s(col).str.to_uppercase()
    return pl.when(c.is_in(["T", "TRUE"])).then(True).when(c.is_in(["F", "FALSE"])).then(False).otherwise(None)


def _bad_bool(col: str) -> pl.Expr:
    return _s(col).is_not_null() & ~_s(col).str.to_uppercase().is_in(["T", "F", "TRUE", "FALSE"])


def _finish(lf: pl.LazyFrame, numeric: dict[str, type[pl.DataType]], bools: list[str]) -> pl.LazyFrame:
    """Cast to the canonical schema and attach a ``_reject`` reason (null when the row is usable)."""
    checks: list[tuple[str, pl.Expr]] = [(f"unparseable_{c}", _bad_num(c, t)) for c, t in numeric.items()]
    checks += [(f"unparseable_{c}", _bad_bool(c)) for c in bools]
    reject: pl.Expr = pl.lit(None, dtype=pl.String)
    for reason, bad in reversed(checks):
        reject = pl.when(bad).then(pl.lit(reason)).otherwise(reject)
    casts = {c: _s(c).cast(t, strict=False) for c, t in numeric.items()} | {c: _bool(c) for c in bools}
    return lf.with_columns(_reject=reject).with_columns(**casts)


def domain_checks(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Add domain-rule rejects (ports, non-negative counters, protocol, state) on top of parse rejects."""
    rules: list[tuple[str, pl.Expr]] = [
        ("missing_core_field", pl.any_horizontal(pl.col(c).is_null() for c in ("ts", "orig_h", "resp_h", "proto"))),
        ("bad_ts", ~(pl.col("ts") > 0)),
        ("bad_port", ~pl.col("orig_p").is_between(0, 65535) | ~pl.col("resp_p").is_between(0, 65535)),
        ("bad_proto", ~pl.col("proto").is_in(["tcp", "udp", "icmp", "unknown_transport"])),
        ("bad_conn_state", pl.col("conn_state").is_not_null() & ~pl.col("conn_state").is_in(CONN_STATES)),
        ("negative_counter", pl.any_horizontal(
            (pl.col(c) < 0).fill_null(False)
            for c in ("duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "resp_pkts")
        )),
    ]
    reject = pl.col("_reject")
    for reason, bad in reversed(rules):
        reject = pl.when(pl.col("_reject").is_null() & bad.fill_null(True)).then(pl.lit(reason)).otherwise(reject)
    return lf.with_columns(_reject=reject)


def split_rejects(df: pl.DataFrame, source: str) -> tuple[pl.DataFrame, dict[str, int]]:
    """Drop rejected rows, log counts per reason, return (canonical rows, reject counts)."""
    counts = dict(df.filter(pl.col("_reject").is_not_null()).group_by("_reject", maintain_order=True).len().iter_rows())
    if counts:
        logger.bind(source=source).warning("rows rejected by validation", rejects=counts, kept=df.height - sum(counts.values()))
    return df.filter(pl.col("_reject").is_null()).select(list(CANONICAL)), counts


def check_sample(df: pl.DataFrame, n: int, seed: int) -> int:
    """Validate up to n rows against the strict Pydantic contract (raises on the first violation).

    The bulk path checks types and domains column-wise; this proves those checks produce contract-valid records.
    """
    rows = df.sample(n=min(n, df.height), seed=seed) if df.height else df
    RECORDS.validate_python(rows.to_dicts())
    return rows.height


# ---------------------------------------------------------------- TON_IoT processed CSV

_TON_RENAME = {
    "src_ip": "orig_h", "src_port": "orig_p", "dst_ip": "resp_h", "dst_port": "resp_p",
    "src_bytes": "orig_bytes", "dst_bytes": "resp_bytes", "src_pkts": "orig_pkts", "src_ip_bytes": "orig_ip_bytes",
    "dst_pkts": "resp_pkts", "dst_ip_bytes": "resp_ip_bytes", "type": "family",
}
_NUMERIC = {
    "ts": pl.Float64, "orig_p": pl.Int32, "resp_p": pl.Int32, "duration": pl.Float64, "orig_bytes": pl.Int64,
    "resp_bytes": pl.Int64, "missed_bytes": pl.Int64, "orig_pkts": pl.Int64, "orig_ip_bytes": pl.Int64,
    "resp_pkts": pl.Int64, "resp_ip_bytes": pl.Int64, "dns_qtype": pl.Int32, "dns_rcode": pl.Int32,
    "http_status_code": pl.Int32, "http_request_body_len": pl.Int64, "http_response_body_len": pl.Int64,
}
_BOOLS = ["dns_AA", "dns_RD", "dns_RA", "dns_rejected", "ssl_resumed", "ssl_established", "weird_notice"]
_TON_COLUMNS = [
    "ts", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "service", "duration", "src_bytes", "dst_bytes",
    "conn_state", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes", "dns_query", "dns_qtype",
    "dns_rcode", "dns_AA", "dns_RD", "dns_RA", "dns_rejected", "ssl_version", "ssl_resumed", "ssl_established",
    "ssl_subject", "http_trans_depth", "http_method", "http_uri", "http_user_agent", "http_status_code",
    "http_request_body_len", "http_response_body_len", "weird_name", "weird_notice", "label", "type",
]


def scan_toniot(paths: list[Path]) -> pl.LazyFrame:
    """Lazily read TON_IoT processed network CSVs (all as strings) and parse them into canonical columns."""
    # Files differ in extra columns (some carry uid, which TriLens does not use), so project before concatenating.
    lf = pl.concat([pl.scan_csv(p, infer_schema=False, encoding="utf8").select(_TON_COLUMNS) for p in paths])
    return parse_toniot(lf)


def parse_toniot(lf: pl.LazyFrame) -> pl.LazyFrame:
    """TON_IoT CSV rows (string columns, original names) to canonical columns plus ``_reject``."""
    lf = lf.rename(_TON_RENAME)
    has = {
        "has_dns": _s("dns_AA").is_not_null(),
        "has_http": _s("http_trans_depth").is_not_null(),
        "has_ssl": _s("ssl_version").is_not_null() | _s("ssl_established").is_not_null(),
        "has_weird": _s("weird_name").is_not_null(),
    }
    lf = _finish(lf.with_columns(**has), _NUMERIC, _BOOLS)
    # TON_IoT writes 0 instead of "-" for absent DNS/HTTP fields; native Zeek has no companion record at all.
    absent = {
        "dns_qtype": "has_dns", "dns_rcode": "has_dns", "http_status_code": "has_http",
        "http_request_body_len": "has_http", "http_response_body_len": "has_http",
    }
    label_bad = ~pl.col("label").is_in(["0", "1"])
    lf = lf.with_columns(
        **{c: pl.when(pl.col(h)).then(pl.col(c)).otherwise(None) for c, h in absent.items()},
        **{c: _s(c) for c in ("proto", "service", "conn_state", "dns_query", "ssl_version", "ssl_subject",
                               "http_method", "http_uri", "http_user_agent", "weird_name", "family")},
        uid=pl.lit(None, dtype=pl.String),
        label=pl.col("label").cast(pl.Int8, strict=False),
        _reject=pl.when(pl.col("_reject").is_null() & label_bad).then(pl.lit("bad_label")).otherwise(pl.col("_reject")),
    )
    return domain_checks(lf.select([*CANONICAL, "_reject"]))


# ---------------------------------------------------------------- native Zeek logs

_CONN_FIELDS = [
    "ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "service", "duration", "orig_bytes",
    "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history", "orig_pkts", "orig_ip_bytes",
    "resp_pkts", "resp_ip_bytes", "tunnel_parents",
]
_CONN_TYPES = [
    "time", "string", "addr", "port", "addr", "port", "enum", "string", "interval", "count", "count", "string", "bool",
    "bool", "count", "string", "count", "count", "count", "count", "set[string]",
]
_ID = ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p"]
_ID_T = ["time", "string", "addr", "port", "addr", "port"]
_LOGS: dict[str, tuple[list[str], list[str], dict[str, str]]] = {
    # log -> (fields, types, zeek field -> canonical column)
    "dns": (
        [*_ID, "proto", "trans_id", "rtt", "query", "qclass", "qclass_name", "qtype", "qtype_name", "rcode",
         "rcode_name", "AA", "TC", "RD", "RA", "Z", "answers", "TTLs", "rejected"],
        [*_ID_T, "enum", "count", "interval", "string", "count", "string", "count", "string", "count", "string",
         "bool", "bool", "bool", "bool", "count", "vector[string]", "vector[interval]", "bool"],
        {"query": "dns_query", "qtype": "dns_qtype", "rcode": "dns_rcode", "AA": "dns_AA", "RD": "dns_RD",
         "RA": "dns_RA", "rejected": "dns_rejected"},
    ),
    "http": (
        [*_ID, "trans_depth", "method", "host", "uri", "referrer", "version", "user_agent", "origin",
         "request_body_len", "response_body_len", "status_code", "status_msg", "info_code", "info_msg", "tags",
         "username", "password", "proxied", "orig_fuids", "orig_filenames", "orig_mime_types", "resp_fuids",
         "resp_filenames", "resp_mime_types"],
        [*_ID_T, "count", "string", "string", "string", "string", "string", "string", "string", "count", "count",
         "count", "string", "count", "string", "set[enum]", "string", "string", "set[string]", "vector[string]",
         "vector[string]", "vector[string]", "vector[string]", "vector[string]", "vector[string]"],
        {"method": "http_method", "uri": "http_uri", "user_agent": "http_user_agent",
         "status_code": "http_status_code", "request_body_len": "http_request_body_len",
         "response_body_len": "http_response_body_len"},
    ),
    "ssl": (
        [*_ID, "version", "cipher", "curve", "server_name", "resumed", "last_alert", "next_protocol", "established",
         "cert_chain_fuids", "client_cert_chain_fuids", "subject", "issuer", "client_subject", "client_issuer",
         "validation_status"],
        [*_ID_T, "string", "string", "string", "string", "bool", "string", "string", "bool", "vector[string]",
         "vector[string]", "string", "string", "string", "string", "string"],
        {"version": "ssl_version", "resumed": "ssl_resumed", "established": "ssl_established",
         "subject": "ssl_subject"},
    ),
    "weird": (
        [*_ID, "name", "addl", "notice", "peer"],
        [*_ID_T, "string", "string", "bool", "string"],
        {"name": "weird_name", "notice": "weird_notice"},
    ),
}


def _read_bytes(path: Path, budget: int) -> bytes:
    raw = path.read_bytes() if path.stat().st_size <= budget else b""
    if path.stat().st_size > budget:
        raise InputError("too_large", f"{path.name} exceeds {budget} bytes")
    if path.suffix == ".gz":
        try:
            with gzip.open(io.BytesIO(raw)) as gz:
                raw = gz.read(budget + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise InputError("malformed_input", f"{path.name}: bad gzip ({exc})") from exc
        if len(raw) > budget:
            raise InputError("too_large", f"{path.name} decompresses beyond {budget} bytes")
    return raw


def _decode(raw: bytes, name: str) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputError("malformed_input", f"{name}: not UTF-8 text") from exc


def _parse_zeek_text(text: str, name: str) -> pl.DataFrame:
    """One Zeek log (TSV with #fields header, or JSON lines) to a frame of strings keyed by Zeek field names."""
    stripped = text.lstrip()
    if not stripped:
        raise InputError("empty_input", f"{name} is empty")
    if stripped.startswith("#separator"):
        fields: list[str] = []
        sep = "\t"
        data: list[str] = []
        for line in text.splitlines():
            if line.startswith("#separator"):
                token = line[len("#separator"):].lstrip(" ")  # Zeek writes "\x09"; a literal tab also works
                sep = bytes(token, "ascii").decode("unicode_escape") if token.startswith("\\x") else token
                if not sep:
                    raise InputError("malformed_input", f"{name}: empty #separator")
            elif line.startswith("#fields"):
                fields = line.split(sep)[1:]
            elif line and not line.startswith("#"):
                data.append(line)
        if not fields:
            raise InputError("malformed_input", f"{name}: TSV log without #fields header")
        if not data:
            raise InputError("empty_input", f"{name} has a header but no records")
        bad = next((i for i, row in enumerate(data) if row.count(sep) != len(fields) - 1), None)
        if bad is not None:
            raise InputError("malformed_input", f"{name}: record {bad + 1} has the wrong number of fields")
        rows = [[_unescape(c) for c in row.split(sep)] if "\\x" in row else row.split(sep) for row in data]
        return pl.DataFrame(rows, schema=dict.fromkeys(fields, pl.String), orient="row")
    if stripped.startswith("{"):
        try:
            recs = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise InputError("malformed_input", f"{name}: invalid JSON line ({exc.msg})") from exc
        if not all(isinstance(r, dict) for r in recs):
            raise InputError("malformed_input", f"{name}: JSON lines must be objects")
        keys = list(dict.fromkeys(k for r in recs for k in r))
        cols = {k: [_json_cell(r.get(k)) for r in recs] for k in keys}
        return pl.DataFrame(cols, schema=dict.fromkeys(keys, pl.String))
    raise InputError("unsupported_format", f"{name}: not a Zeek TSV or JSON log")


def _unescape(cell: str) -> str:
    r"""Undo Zeek's TSV escaping: each run of \xHH is a byte sequence, decoded as UTF-8."""
    return _ESCAPED.sub(lambda m: bytes.fromhex(m.group(0).replace("\\x", "")).decode("utf-8", "backslashreplace"),
                        cell)


def _json_cell(v: object) -> str | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, list):
        return ",".join(str(x) for x in v) if v else "(empty)"
    return str(v)


def _ts_column(df: pl.DataFrame) -> pl.DataFrame:
    """Accept epoch seconds or ISO-8601 timestamps (Zeek's JSON::TS_ISO8601) as text."""
    if "ts" not in df.columns:  # reported as unsupported_format by the caller's field check
        return df
    numeric = df["ts"].cast(pl.Float64, strict=False)
    if numeric.null_count() == df.height and df.height:
        iso = df["ts"].str.to_datetime(time_zone="UTC", strict=False)
        numeric = (iso.dt.epoch("us") / 1e6).cast(pl.Float64)
        return df.with_columns(ts=numeric.cast(pl.String))
    return df


def _find_log(directory: Path, log: str) -> Path | None:
    for name in (f"{log}.log", f"{log}.log.gz", f"{log}.json", f"{log}.json.gz"):
        if (directory / name).is_file():
            return directory / name
    return None


def read_zeek(path: Path, max_bytes: int) -> pl.DataFrame:
    """Read a Zeek log directory (conn plus optional dns/http/ssl/weird) or a single conn log into canonical rows.

    Companion logs are joined on ``uid`` taking each connection's first record, matching how TON_IoT built its rows.

    Raises:
        InputError: for missing, empty, oversized, malformed or unsupported input.
    """
    if not path.exists():
        raise InputError("missing_conn_log", f"{path} does not exist")
    conn_path = _find_log(path, "conn") if path.is_dir() else path
    if conn_path is None:
        raise InputError("missing_conn_log", f"no conn.log in {path.name}")
    conn = _ts_column(_parse_zeek_text(_decode(_read_bytes(conn_path, max_bytes), conn_path.name), conn_path.name))
    missing = [f for f in ("ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto") if f not in conn.columns]
    if missing:
        raise InputError("unsupported_format", f"{conn_path.name}: not a conn log (missing {missing})")
    if "uid" not in conn.columns:
        conn = conn.with_columns(uid=pl.lit(None, dtype=pl.String))
    out = conn.rename({"id.orig_h": "orig_h", "id.orig_p": "orig_p", "id.resp_h": "resp_h", "id.resp_p": "resp_p"})
    for log, (*_, mapping) in _LOGS.items():
        comp_path = _find_log(path, log) if path.is_dir() else None
        comp = None
        if comp_path is not None:
            comp = _ts_column(_parse_zeek_text(_decode(_read_bytes(comp_path, max_bytes), comp_path.name), comp_path.name))
        if comp is None or "uid" not in comp.columns:
            out = out.with_columns(pl.lit(False).alias(f"has_{log}"), *(pl.lit(None, dtype=pl.String).alias(c)
                                                                          for c in mapping.values()))
            continue
        first = (comp.with_columns(_t=pl.col("ts").cast(pl.Float64, strict=False)).sort("_t")
                 .unique(subset="uid", keep="first", maintain_order=True))
        first = first.select("uid", *(pl.col(z).alias(c) if z in first.columns else pl.lit(None, dtype=pl.String).alias(c)
                                      for z, c in mapping.items()), pl.lit(True).alias(f"has_{log}"))
        out = out.join(first, on="uid", how="left").with_columns(pl.col(f"has_{log}").fill_null(False))
    for c in CANONICAL:
        if c not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.String).alias(c))
    lf = _finish(out.lazy(), _NUMERIC, _BOOLS).with_columns(
        **{c: _s(c) for c in ("proto", "service", "conn_state", "dns_query", "ssl_version", "ssl_subject",
                               "http_method", "http_uri", "http_user_agent", "weird_name", "uid")},
        label=pl.lit(None, dtype=pl.Int8),
        family=pl.lit(None, dtype=pl.String),
    )
    return domain_checks(lf.select([*CANONICAL, "_reject"])).collect()


# ---------------------------------------------------------------- writer (sample generation, parity tests)


def synth_uid(df: pl.DataFrame) -> pl.DataFrame:
    """Give rows without a uid a deterministic Zeek-style uid derived from their content and position."""
    keys = df.select(pl.concat_str([pl.col(c).cast(pl.String).fill_null("-") for c in
                                    ("ts", "orig_h", "orig_p", "resp_h", "resp_p", "proto")], separator="|"))
    uids = ["C" + hashlib.sha1(f"{i}|{k}".encode()).hexdigest()[:17] for i, k in enumerate(keys.to_series())]
    return df.with_columns(uid=pl.when(pl.col("uid").is_null()).then(pl.Series(uids)).otherwise(pl.col("uid")))


def _fmt(v: object, zeek_type: str) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "T" if v else "F"
    if zeek_type == "time":
        return f"{v:.6f}"
    if isinstance(v, float):
        return repr(v)
    text = str(v)
    return text.replace("\\", "\\x5c").replace("\t", "\\x09").replace("\n", "\\x0a") if text else "(empty)"


def write_zeek(df: pl.DataFrame, out_dir: Path, fmt: Literal["tsv", "json"] = "tsv") -> None:
    """Write canonical rows as native Zeek conn/dns/http/ssl/weird logs (TSV with headers, or JSON lines)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = synth_uid(df.sort("ts", *(c for c in df.columns if c != "ts"), maintain_order=True))  # a total order: uids number the rows
    rows = df.to_dicts()
    conn_map = {"id.orig_h": "orig_h", "id.orig_p": "orig_p", "id.resp_h": "resp_h", "id.resp_p": "resp_p"}
    specs: dict[str, tuple[list[str], list[str], dict[str, str], str | None]] = {
        "conn": (_CONN_FIELDS, _CONN_TYPES, {k: k for k in _CONN_FIELDS} | conn_map, None)
    }
    for log, (fields, types, mapping) in _LOGS.items():
        specs[log] = (fields, types, {f: f for f in _ID} | conn_map | mapping, f"has_{log}")
    for log, (fields, types, mapping, flag) in specs.items():
        sel = [r for r in rows if flag is None or r[flag]]
        if not sel:
            continue
        lines: list[str] = []
        if fmt == "tsv":
            lines += ["#separator \\x09", "#set_separator\t,", "#empty_field\t(empty)", "#unset_field\t-",
                      f"#path\t{log}", "#fields\t" + "\t".join(fields), "#types\t" + "\t".join(types)]
            for r in sel:
                lines.append("\t".join(_fmt(r.get(mapping.get(f, ""), None), t) for f, t in zip(fields, types, strict=True)))
        else:
            for r in sel:
                obj = {f: r.get(mapping.get(f, "")) for f in fields}
                lines.append(json.dumps({k: v for k, v in obj.items() if v is not None}))
        (out_dir / f"{log}.log").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
