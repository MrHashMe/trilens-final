"""Host-windows: the unit TriLens scores. One path for training data and live Zeek input.

A window is every connection a local originator opens in one fixed ``window_seconds`` slot. Labels exist only for
TON_IoT; live input goes through the same functions with ``label``/``family`` null.
"""

import hashlib
import ipaddress
from functools import cache

import numpy as np
import polars as pl

from trilens.data.schema import CANONICAL, CONN_STATES, STRING_FIELDS
from trilens.utils.config import DataConfig

# ---------------------------------------------------------------- fixed vocabularies (not fitted on data)

PROTO = ("tcp", "udp", "icmp")
SERVICE = ("dns", "http", "ssl", "dhcp", "ftp", "smtp", "ssh", "smb", "dce_rpc")
DNS_QTYPE = (1, 28, 5, 12, 15, 16, 33, 255, 6, 2)
DNS_RCODE = (0, 2, 3, 5)
HTTP_METHOD = ("GET", "POST", "HEAD", "PUT")
SSL_VERSION = ("SSLv3", "TLSv10", "TLSv11", "TLSv12", "TLSv13")
LOG_NUMERIC = (
    "duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts", "orig_ip_bytes", "resp_ip_bytes",
    "missed_bytes", "dt", "http_request_body_len", "http_response_body_len",
)
BINARY = (
    "has_dns", "has_http", "has_ssl", "has_weird", "new_resp", "resp_private", "dns_AA", "dns_RD", "dns_RA",
    "dns_rejected", "ssl_resumed", "ssl_established", "weird_notice", "bytes_missing",
)
CONTEXT = ("log_events", "log_distinct_resp_h", "log_distinct_resp_p", "log_distinct_orig_p", "log_span_s", "log_strings")
# Total order inside a window (rows are deduplicated first). uid is excluded: TON_IoT rows have none and native Zeek
# uids are random, so ordering by it would make the same traffic featurise differently per source.
ORDER = [c for c in CANONICAL if c not in ("orig_h", "uid")]
TACTIC = {  # MITRE ATT&CK v19 enterprise tactic per TON_IoT family (window contract field)
    "scanning": "TA0043 Reconnaissance", "dos": "TA0040 Impact", "ddos": "TA0040 Impact",
    "password": "TA0006 Credential Access", "xss": "TA0001 Initial Access", "injection": "TA0001 Initial Access",
    "backdoor": "TA0011 Command and Control", "ransomware": "TA0040 Impact",
}


def _onehot(expr: pl.Expr, vocab: tuple, name: str, none: bool = True, other: bool = True) -> list[pl.Expr]:
    """One column per vocabulary value, plus optional ``none`` (null) and ``other`` (outside the vocabulary)."""
    cols = [(expr == v).fill_null(False).alias(f"{name}={v}") for v in vocab]
    if none:
        cols.append(expr.is_null().alias(f"{name}=none"))
    if other:
        cols.append((expr.is_not_null() & ~expr.is_in(list(vocab))).fill_null(False).alias(f"{name}=other"))
    return cols


def _service_token() -> pl.Expr:
    """First vocabulary service named in Zeek's (possibly compound) service field, e.g. 'gssapi;smb;ntlm' -> smb."""
    svc = pl.col("service").str.to_lowercase()
    out = pl.lit(None, dtype=pl.String)
    for v in reversed(SERVICE):
        out = pl.when(svc.str.contains(rf"(^|[,;]){v}($|[,;])")).then(pl.lit(v)).otherwise(out)
    return pl.when(svc.is_null()).then(None).otherwise(out.fill_null("other"))


def _status_class() -> pl.Expr:
    s = pl.col("http_status_code")
    return pl.when(s.is_between(100, 599)).then((s // 100).cast(pl.String) + "xx").otherwise(
        pl.when(s.is_null()).then(None).otherwise(pl.lit("bad")))


def event_feature_names() -> list[str]:
    """Column order of the event feature matrix (fixed; changing it invalidates checkpoints)."""
    probe = pl.DataFrame(schema={**CANONICAL, "dt": pl.Float64, "new_resp": pl.Boolean, "resp_private": pl.Boolean})
    return list(_event_exprs_frame(probe).columns)


def _event_exprs_frame(ev: pl.DataFrame) -> pl.DataFrame:
    numerics = [pl.col(c).cast(pl.Float64).fill_null(0).clip(lower_bound=0).log1p().alias(f"log_{c}") for c in LOG_NUMERIC]
    binaries = [(pl.col(c) if c not in ("bytes_missing",) else
                 pl.col("orig_bytes").is_null() | pl.col("resp_bytes").is_null()).fill_null(False).alias(c)
                for c in BINARY]
    port = pl.col("resp_p")
    onehots = (
        _onehot(pl.col("proto"), PROTO, "proto", none=False)
        + _onehot(_service_token(), (*SERVICE, "other"), "service", other=False)
        + _onehot(pl.col("conn_state"), CONN_STATES, "conn_state", other=False)  # unknown states are rejected
        + _onehot(pl.col("dns_qtype"), DNS_QTYPE, "dns_qtype")
        + _onehot(pl.col("dns_rcode"), DNS_RCODE, "dns_rcode")
        + _onehot(pl.col("http_method").str.to_uppercase(), HTTP_METHOD, "http_method")
        + _onehot(_status_class(), ("1xx", "2xx", "3xx", "4xx", "5xx"), "http_status")
        + _onehot(pl.col("ssl_version"), SSL_VERSION, "ssl_version")
        + [(port < 1024).fill_null(False).alias("port=well_known"),
           port.is_between(1024, 49151).fill_null(False).alias("port=registered"),
           (port > 49151).fill_null(False).alias("port=dynamic")]
    )
    return ev.select(*numerics, *binaries, *onehots)


@cache
def _networks(nets: tuple[str, ...]) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    return tuple(ipaddress.ip_network(n) for n in nets)


def local_hosts(hosts: pl.Series, networks: list[str]) -> list[str]:
    """Distinct addresses that fall inside the configured local networks (invalid strings are not local)."""
    nets = _networks(tuple(networks))
    out = []
    for h in hosts.drop_nulls().unique().to_list():
        try:
            ip = ipaddress.ip_address(h)
        except ValueError:
            continue
        if any(ip in n for n in nets):
            out.append(h)
    return sorted(out)


# ---------------------------------------------------------------- cleaning (labelled source only)


def clean_labelled(df: pl.DataFrame, cfg: DataConfig) -> tuple[pl.DataFrame, dict[str, int]]:
    """Apply the TON_IoT label-noise and scope rules; return kept rows and per-rule drop counts.

    Rules (docs/decisions.md D-ROUTER-DNS, D-MITM, D-LOCAL, D-DEDUP): attack-labelled DNS to the gateway resolver is
    label noise; excluded families are dropped; only local originators define hosts; exact duplicates are removed.
    """
    stats: dict[str, int] = {"rows_in": df.height}
    router_dns = (pl.col("label") == 1) & (pl.col("resp_h") == cfg.router_ip) & (pl.col("resp_p") == 53)
    stats["dropped_router_dns_attack"] = df.select(router_dns.sum()).item()
    df = df.filter(~router_dns)
    excluded = pl.col("family").is_in(cfg.excluded_families)
    stats["dropped_excluded_family"] = df.select(excluded.sum()).item()
    df = df.filter(~excluded)
    local = local_hosts(df["orig_h"], cfg.local_networks)
    stats["dropped_nonlocal_originator"] = df.height - df.select(pl.col("orig_h").is_in(local).sum()).item()
    df = df.filter(pl.col("orig_h").is_in(local))
    before = df.height
    df = df.unique(maintain_order=False)
    stats["dropped_duplicate"] = before - df.height
    stats["rows_out"] = df.height
    return df, stats


# ---------------------------------------------------------------- windows


def build_windows(df: pl.DataFrame, cfg: DataConfig, local: list[str] | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Group canonical rows into host-windows.

    Args:
        df: Canonical rows (already cleaned for labelled data).
        cfg: Data config (window length, event cap, local networks, label rule).
        local: Local originators; computed from ``cfg.local_networks`` when omitted.

    Returns:
        (windows, events): one row per window with labels, context, strings and identifiers; and the kept events
        (at most ``max_events`` per window, evenly spaced in time order) with ``window_id`` and ``pos``.
    """
    local = local if local is not None else local_hosts(df["orig_h"], cfg.local_networks)
    w = cfg.window_seconds
    df = (df.filter(pl.col("orig_h").is_in(local))
          .with_columns(slot=(pl.col("ts") // w).cast(pl.Int64))
          .with_columns(window_id=pl.col("orig_h") + "|" + pl.col("slot").cast(pl.String))
          .sort(["window_id", *ORDER], nulls_last=True))
    keys = ["window_id", "orig_h", "slot"]
    base = df.group_by(keys).agg(
        n_events=pl.len(),
        n_attack=(pl.col("label") == 1).sum(),
        labelled=pl.col("label").is_not_null().all(),
        distinct_resp_h=pl.col("resp_h").n_unique(),
        distinct_resp_p=pl.col("resp_p").n_unique(),
        distinct_orig_p=pl.col("orig_p").n_unique(),
        span_s=pl.col("ts").max() - pl.col("ts").min(),
    )
    fam = (df.filter(pl.col("label") == 1).group_by("window_id", "family").len()
           .sort(["window_id", "len", "family"], descending=[False, True, False])
           .group_by("window_id", maintain_order=True).first().select("window_id", "family"))
    svc = (df.with_columns(pl.col("service").fill_null("-")).group_by("window_id", "service").len()
           .sort(["window_id", "len", "service"], descending=[False, True, False])
           .group_by("window_id", maintain_order=True).first().select("window_id", dominant_service="service"))
    port = (df.group_by("window_id", "resp_p").len()
            .sort(["window_id", "len", "resp_p"], descending=[False, True, False])
            .group_by("window_id", maintain_order=True).first().select("window_id", top_resp_p="resp_p"))
    strings = window_strings(df, cfg.max_strings_per_window)
    windows = (base.join(fam, on="window_id", how="left").join(svc, on="window_id", how="left")
               .join(port, on="window_id", how="left").join(strings, on="window_id", how="left")
               .with_columns(pl.col("strings").fill_null([]), pl.col("n_strings").fill_null(0))
               .with_columns(_category(cfg), attack_fraction=pl.col("n_attack") / pl.col("n_events")))
    windows = windows.with_columns(
        tactic=pl.col("family").replace_strict(TACTIC, default=None, return_dtype=pl.String),
        host_octet=pl.col("orig_h").str.extract(r"\.(\d+)$").cast(pl.Int32, strict=False).fill_null(0),
        hour=((pl.col("slot") * w // 3600) % 24).cast(pl.Int32),
        views=pl.struct(conn=pl.lit(True), strings=pl.col("n_strings") > 0, graph=pl.lit(False),
                        timeseries=pl.lit(False)),
        **{c: f for c, f in zip(CONTEXT, (
            pl.col("n_events").log1p(), pl.col("distinct_resp_h").log1p(), pl.col("distinct_resp_p").log1p(),
            pl.col("distinct_orig_p").log1p(), pl.col("span_s").clip(lower_bound=0).log1p(),
            pl.col("n_strings").log1p()), strict=True)},
    ).sort("window_id")
    events = sample_events(df, cfg.max_events)
    return windows, events


def _category(cfg: DataConfig) -> pl.Expr:
    frac = pl.col("n_attack") / pl.col("n_events")
    return (pl.when(~pl.col("labelled")).then(None)
            .when(frac == 0).then(pl.lit("normal"))
            .when(frac >= cfg.min_attack_fraction).then(pl.lit("attack"))
            .otherwise(pl.lit("ambiguous")).alias("category"))


def window_strings(df: pl.DataFrame, cap: int) -> pl.DataFrame:
    """Top ``cap`` distinct prefixed strings per window by frequency (ties by value), plus the distinct count."""
    def norm(col: str) -> pl.Expr:  # DNS names are case-insensitive; the root dot is not part of the name
        return pl.col(col).str.to_lowercase().str.strip_suffix(".") if col == "dns_query" else pl.col(col)

    parts = [df.select("window_id", s=pl.lit(f"[{tag}] ") + norm(col)).filter(pl.col("s").is_not_null())
             for col, tag in STRING_FIELDS.items()]
    long = pl.concat(parts).group_by("window_id", "s").len()
    return (long.sort(["window_id", "len", "s"], descending=[False, True, False])
            .group_by("window_id", maintain_order=True)
            .agg(strings=pl.col("s").head(cap), n_strings=pl.len()))


def sample_events(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """Keep at most k events per window, evenly spaced over the window's time-ordered rows (deterministic).

    Row r of n is kept iff r == floor(i*n/k) for some integer 0 <= i < k (pure integer arithmetic, no hashing).
    """
    r = pl.int_range(pl.len()).over("window_id")
    n = pl.len().over("window_id")
    i = (r * k + n - 1) // n
    keep = (n <= k) | (((i * n) // k == r) & (i < k))
    ev = df.filter(keep).with_columns(pos=pl.int_range(pl.len()).over("window_id").cast(pl.Int32))
    return ev.with_columns(
        dt=pl.col("ts").diff().over("window_id").fill_null(0).clip(lower_bound=0),
        new_resp=pl.col("resp_h").is_first_distinct().over("window_id"),
    )


def featurise(events: pl.DataFrame, networks: list[str]) -> np.ndarray:
    """Event feature matrix (float32, rows in ``events`` order); columns are ``event_feature_names()``."""
    local = local_hosts(events["resp_h"], networks) if events.height else []
    ev = events.with_columns(resp_private=pl.col("resp_h").is_in(local))
    return _event_exprs_frame(ev).cast(pl.Float32).to_numpy()


def content_hashes(windows: pl.DataFrame, events: pl.DataFrame, feats: np.ndarray) -> pl.DataFrame:
    """sha256 of each window's kept event features plus context: identical traffic gets an identical hash."""
    order = events.select("window_id").with_row_index("row")
    spans = order.group_by("window_id", maintain_order=True).agg(lo=pl.col("row").min(), hi=pl.col("row").max())
    ctx = dict(zip(windows["window_id"], windows.select(CONTEXT).to_numpy().astype(np.float32), strict=True))
    out = []
    for wid, lo, hi in spans.iter_rows():
        h = hashlib.sha256(np.ascontiguousarray(feats[lo: hi + 1]).tobytes())
        h.update(ctx[wid].tobytes())
        out.append((wid, h.hexdigest()[:24]))
    return pl.DataFrame(out, schema={"window_id": pl.String, "content_hash": pl.String}, orient="row")
