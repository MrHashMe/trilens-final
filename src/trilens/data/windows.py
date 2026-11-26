"""Host-windows: the unit TriLens scores. One path for training data and live Zeek input.

A window is every connection a local originator opens in one fixed ``window_seconds`` slot. Labels exist only for
TON_IoT/CIC/UWF; live input goes through the same functions with ``label``/``family`` null. True inter-arrival
gaps (``dt``), normalized window-relative offsets (``rel_t``), and Dual-Branch 2D traffic images are computed
from 100% of raw window rows BEFORE ``sample_events()`` caps windows to ``max_events``.
"""

import hashlib
import ipaddress
import re
from functools import cache

import numpy as np
import polars as pl
from loguru import logger

from trilens.data.schema import CANONICAL, CONN_STATES, STRING_FIELDS
from trilens.data.traffic_image import TrafficImageBatch, build_traffic_images
from trilens.utils.config import DataConfig

# ---------------------------------------------------------------- fixed vocabularies (not fitted on data)

PROTO = ("tcp", "udp", "icmp")
SERVICE = ("dns", "http", "ssl", "dhcp", "ftp", "smtp", "ssh", "smb", "dce_rpc")
DNS_QTYPE = (1, 28, 5, 12, 15, 16, 33, 255, 6, 2)
DNS_RCODE = (0, 2, 3, 5)
HTTP_METHOD = ("GET", "POST", "HEAD", "PUT")
SSL_VERSION = ("SSLv3", "TLSv10", "TLSv11", "TLSv12", "TLSv13")
LOG_NUMERIC = (
    "duration",
    "orig_bytes",
    "resp_bytes",
    "orig_pkts",
    "resp_pkts",
    "orig_ip_bytes",
    "resp_ip_bytes",
    "missed_bytes",
    "dt",
    "http_request_body_len",
    "http_response_body_len",
)
BINARY = (
    "has_dns",
    "has_http",
    "has_ssl",
    "has_weird",
    "new_resp",
    "resp_private",
    "dns_AA",
    "dns_RD",
    "dns_RA",
    "dns_rejected",
    "ssl_resumed",
    "ssl_established",
    "weird_notice",
    "bytes_missing",
)
CONTEXT = (
    "log_events",
    "log_distinct_resp_h",
    "log_distinct_resp_p",
    "log_distinct_orig_p",
    "log_span_s",
    "log_strings",
)
# Total order inside a window (rows are deduplicated first). uid is excluded: TON_IoT rows have none and native Zeek
# uids are random, so ordering by it would make the same traffic featurise differently per source.
ORDER = [c for c in CANONICAL if c not in ("orig_h", "uid")]
TACTIC = {  # MITRE ATT&CK v19.2 enterprise tactic per TON_IoT family (window contract field)
    "scanning": "TA0043 Reconnaissance",
    "dos": "TA0040 Impact",
    "ddos": "TA0040 Impact",
    "password": "TA0006 Credential Access",
    "xss": "TA0001 Initial Access",
    "injection": "TA0001 Initial Access",
    "backdoor": "TA0011 Command and Control",
    "ransomware": "TA0040 Impact",
}

# Explicit feature-type partitions (Spec §2.2): 11 log1p numerics + 1 rel_t = 12 continuous cols; rest binary/one-hot.
LOG_DT_IDX: int = LOG_NUMERIC.index("dt")
REL_T_IDX: int = len(LOG_NUMERIC)
CONT_IDX: tuple[int, ...] = tuple(range(len(LOG_NUMERIC) + 1))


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
    return (
        pl.when(s.is_between(100, 599))
        .then((s // 100).cast(pl.String) + "xx")
        .otherwise(pl.when(s.is_null()).then(None).otherwise(pl.lit("bad")))
    )


@cache
def event_feature_names() -> list[str]:
    """Column order of the event feature matrix (fixed; changing it invalidates checkpoints)."""
    probe = pl.DataFrame(
        schema={
            **CANONICAL,
            "dt": pl.Float64,
            "rel_t": pl.Float64,
            "new_resp": pl.Boolean,
            "resp_private": pl.Boolean,
        }
    )
    return list(_event_exprs_frame(probe).columns)


def _event_exprs_frame(ev: pl.DataFrame) -> pl.DataFrame:
    numerics = [
        pl.col(c).cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p().alias(f"log_{c}")
        for c in LOG_NUMERIC
    ]
    rel_t = pl.col("rel_t").cast(pl.Float64).fill_null(0.0).clip(0.0, 1.0).alias("rel_t")
    binaries = [
        (
            pl.col(c)
            if c not in ("bytes_missing",)
            else pl.col("orig_bytes").is_null() | pl.col("resp_bytes").is_null()
        )
        .fill_null(False)
        .alias(c)
        for c in BINARY
    ]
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
        + [
            (port < 1024).fill_null(False).alias("port=well_known"),
            port.is_between(1024, 49151).fill_null(False).alias("port=registered"),
            (port > 49151).fill_null(False).alias("port=dynamic"),
        ]
    )
    return ev.select(*numerics, rel_t, *binaries, *onehots)


BIN_IDX: tuple[int, ...] = tuple(range(len(CONT_IDX), len(event_feature_names())))


@cache
def _networks(nets: tuple[str, ...]) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    return tuple(ipaddress.ip_network(n, strict=False) for n in nets)


def _ip_in_networks(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    nets: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    """Return True if ``ip`` (or its IPv4-mapped form ``::ffff:a.b.c.d``) falls in any CIDR in ``nets``."""
    mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
    for n in nets:
        if ip.version == n.version and ip in n:
            return True
        if mapped is not None and n.version == 4 and mapped in n:
            return True
    return False


def local_hosts(hosts: pl.Series, networks: list[str]) -> list[str]:
    """Distinct addresses that fall inside the configured local networks (invalid strings are not local)."""
    nets = _networks(tuple(networks))
    out = []
    for h in hosts.drop_nulls().unique().to_list():
        try:
            ip = ipaddress.ip_address(h)
        except ValueError:
            continue
        if _ip_in_networks(ip, nets):
            out.append(h)
    return sorted(out)


def _local_originator_mask(
    df: pl.DataFrame,
    networks: list[str],
    local: list[str] | None = None,
    *,
    force_local_nets: bool = False,
) -> pl.Expr:
    """Boolean expression selecting local-originator rows.

    When ``force_local_nets=True``, user-supplied ``networks`` override Zeek ``local_orig`` (needed for stock
    ``zeek -r`` captures where ``Site::local_nets`` was left unconfigured and every row has ``local_orig=F``).
    When ``force_local_nets=False`` and ``local_orig`` is present with zero ``True`` values across the entire
    capture while ``networks`` matches originators, falls back to ``networks`` with a warning. Preserves
    explicit ``local_orig`` whenever at least one row is marked ``local_orig=True`` (keeping blind UWF exact).
    """
    if local is not None:
        return pl.col("orig_h").is_in(local)
    fallback = local_hosts(df["orig_h"], networks) if df.height else []
    if force_local_nets:
        return pl.col("orig_h").is_in(fallback)
    if "local_orig" in df.columns:
        has_explicit_true = bool((df["local_orig"] == True).any()) if df.height else False  # noqa: E712
        all_nonnull_false = (
            df.height > 0 and not has_explicit_true and df["local_orig"].null_count() < df.height
        )
        if all_nonnull_false and fallback:
            logger.bind(matched_hosts=len(fallback), networks=networks).warning(
                "all non-null local_orig values are False; falling back to local_networks CIDR match"
            )
            return pl.col("orig_h").is_in(fallback)
        return (
            pl.when(pl.col("local_orig").is_not_null())
            .then(pl.col("local_orig"))
            .otherwise(pl.col("orig_h").is_in(fallback))
        )
    return pl.col("orig_h").is_in(fallback)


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
    is_local = _local_originator_mask(df, cfg.local_networks)
    stats["dropped_nonlocal_originator"] = df.height - df.select(is_local.sum()).item()
    df = df.filter(is_local)
    before = df.height
    df = df.unique(maintain_order=False)
    stats["dropped_duplicate"] = before - df.height
    stats["rows_out"] = df.height
    return df, stats


# ---------------------------------------------------------------- windows


def build_windows_with_images(
    df: pl.DataFrame,
    cfg: DataConfig,
    local: list[str] | None = None,
    *,
    force_local_nets: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, TrafficImageBatch]:
    """Group canonical rows into host-windows AND build Dual-Branch 2D traffic images before subsampling.

    Computes ``true_dt = ts.diff()``, ``rel_t = (ts - slot_start) / window_seconds``, ``new_resp``, and
    Dual-Branch Modality-3 images from 100% of raw window rows BEFORE ``sample_events()`` caps windows to
    ``cfg.max_events``.

    Args:
        df: Canonical rows (already cleaned for labelled data).
        cfg: Data config (window length, event cap, local networks, label rule).
        local: Optional explicit list of local originators; when omitted, uses ``local_orig`` when non-null
            with fallback to ``cfg.local_networks``.
        force_local_nets: When ``True``, compute ``local_orig`` and ``local_resp`` strictly from
            ``cfg.local_networks`` (overriding stock ``zeek -r`` ``local_orig=F``/``local_resp=F``).

    Returns:
        ``(windows, events, images)``: window metadata frame sorted by ``window_id``, sampled events frame
        with pre-subsampling ``dt``/``rel_t``/``new_resp`` and ``pos``, and ``TrafficImageBatch`` sorted by
        ``window_id``.
    """
    w = cfg.window_seconds
    if force_local_nets and df.height:
        loc_orig = local_hosts(df["orig_h"], cfg.local_networks)
        loc_resp = local_hosts(df["resp_h"], cfg.local_networks)
        df = df.with_columns(
            local_orig=pl.col("orig_h").is_in(loc_orig),
            local_resp=pl.col("resp_h").is_in(loc_resp),
        )
    is_local = _local_originator_mask(df, cfg.local_networks, local, force_local_nets=force_local_nets)
    order_cols = [c for c in ORDER if c in df.columns]
    df = (
        df.filter(is_local)
        .with_columns(slot=(pl.col("ts") // w).cast(pl.Int64))
        .with_columns(window_id=pl.col("orig_h") + "|" + pl.col("slot").cast(pl.String))
        .sort(["window_id", *order_cols], nulls_last=True)
    )
    # Build Modality-3 dual-branch images from 100% of raw window rows BEFORE sample_events()!
    images = build_traffic_images(df, w)

    # Compute true inter-arrival gaps and window-relative time offsets BEFORE sample_events()!
    df = df.with_columns(
        dt=pl.col("ts").diff().over("window_id").fill_null(0.0).clip(lower_bound=0.0),
        rel_t=((pl.col("ts") - (pl.col("slot") * w).cast(pl.Float64)) / float(w)).clip(0.0, 1.0),
        new_resp=pl.col("resp_h").is_first_distinct().over("window_id"),
    )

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
    fam = (
        df.filter(pl.col("label") == 1)
        .group_by("window_id", "family")
        .len()
        .sort(["window_id", "len", "family"], descending=[False, True, False])
        .group_by("window_id", maintain_order=True)
        .first()
        .select("window_id", "family")
    )
    svc = (
        df.with_columns(pl.col("service").fill_null("-"))
        .group_by("window_id", "service")
        .len()
        .sort(["window_id", "len", "service"], descending=[False, True, False])
        .group_by("window_id", maintain_order=True)
        .first()
        .select("window_id", dominant_service="service")
    )
    port = (
        df.group_by("window_id", "resp_p")
        .len()
        .sort(["window_id", "len", "resp_p"], descending=[False, True, False])
        .group_by("window_id", maintain_order=True)
        .first()
        .select("window_id", top_resp_p="resp_p")
    )
    strings = window_strings(df, cfg.max_strings_per_window)
    peaks = pl.DataFrame(
        {
            "window_id": pl.Series(images.window_ids, dtype=pl.String),
            "periodicity_peak": pl.Series(images.periodicity_peak, dtype=pl.Float32),
        }
    )
    windows = (
        base.join(fam, on="window_id", how="left")
        .join(svc, on="window_id", how="left")
        .join(port, on="window_id", how="left")
        .join(strings, on="window_id", how="left")
        .join(peaks, on="window_id", how="left")
        .with_columns(
            pl.col("strings").fill_null([]),
            pl.col("n_strings").fill_null(0),
            pl.col("periodicity_peak").fill_null(0.0),
        )
        .with_columns(_category(cfg), attack_fraction=pl.col("n_attack") / pl.col("n_events"))
    )
    windows = windows.with_columns(
        tactic=pl.col("family").replace_strict(TACTIC, default=None, return_dtype=pl.String),
        host_octet=pl.col("orig_h").str.extract(r"\.(\d+)$").cast(pl.Int32, strict=False).fill_null(0),
        hour=((pl.col("slot") * w // 3600) % 24).cast(pl.Int32),
        views=pl.struct(conn=pl.lit(True), strings=pl.col("n_strings") > 0, image=pl.lit(True)),
        **{
            c: f
            for c, f in zip(
                CONTEXT,
                (
                    pl.col("n_events").log1p(),
                    pl.col("distinct_resp_h").log1p(),
                    pl.col("distinct_resp_p").log1p(),
                    pl.col("distinct_orig_p").log1p(),
                    pl.col("span_s").clip(lower_bound=0).log1p(),
                    pl.col("n_strings").log1p(),
                ),
                strict=True,
            )
        },
    ).sort("window_id")
    events = sample_events(df, cfg.max_events, window_seconds=w)
    return windows, events, images


def build_windows(
    df: pl.DataFrame,
    cfg: DataConfig,
    local: list[str] | None = None,
    *,
    force_local_nets: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Group canonical rows into host-windows (compat wrapper returning ``(windows, events)``).

    Args:
        df: Canonical rows (already cleaned for labelled data).
        cfg: Data config (window length, event cap, local networks, label rule).
        local: Local originators; computed from ``local_orig`` / ``cfg.local_networks`` when omitted.
        force_local_nets: Override ``local_orig``/``local_resp`` strictly from ``cfg.local_networks``.

    Returns:
        ``(windows, events)`` sorted by ``window_id``.
    """
    windows, events, _ = build_windows_with_images(df, cfg, local, force_local_nets=force_local_nets)
    return windows, events


_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def sanitize_display_string(text: str, max_len: int = 256) -> str:
    """Sanitize control characters and bound display length for verdict evidence without mutating model hashes."""
    cleaned = _CONTROL_RE.sub(" ", text).strip()
    if len(cleaned) > max_len:
        return cleaned[: max(max_len - 3, 1)] + "..."
    return cleaned


def _category(cfg: DataConfig) -> pl.Expr:
    frac = pl.col("n_attack") / pl.col("n_events")
    return (
        pl.when(~pl.col("labelled"))
        .then(None)
        .when(frac == 0)
        .then(pl.lit("normal"))
        .when(frac >= cfg.min_attack_fraction)
        .then(pl.lit("attack"))
        .otherwise(pl.lit("ambiguous"))
        .alias("category")
    )


def window_strings(df: pl.DataFrame, cap: int) -> pl.DataFrame:
    """Top ``cap`` distinct prefixed strings per window by frequency (ties by value), plus distinct count.

    Extracts ``[dns]`` (from ``dns_query`` and TLS 1.3 ``ssl_server_name`` SNI when ``dns_query`` is absent),
    ``[uri]`` (combining ``http_host`` + ``http_uri`` when available), ``[ua]``, ``[tls]``, and ``[weird]``.
    """

    def norm_dns(col: str) -> pl.Expr:
        stripped = pl.col(col).str.to_lowercase().str.strip_suffix(".")
        return pl.when(stripped.str.strip_chars().str.len_chars() > 0).then(stripped).otherwise(None)

    parts: list[pl.DataFrame] = []
    field_map = dict(STRING_FIELDS)
    if "weird_name" in df.columns and "weird_name" not in field_map:
        field_map["weird_name"] = "weird"

    for col, tag in field_map.items():
        if col not in df.columns:
            continue
        if col == "dns_query":
            expr = norm_dns(col)
        elif col == "http_uri" and "http_host" in df.columns:
            uri = pl.col("http_uri")
            host = pl.col("http_host")
            expr = (
                pl.when(uri.is_not_null() & host.is_not_null() & uri.str.starts_with("/"))
                .then(host + uri)
                .otherwise(uri)
            )
        else:
            expr = pl.col(col)
        parts.append(df.select("window_id", s=pl.lit(f"[{tag}] ") + expr).filter(pl.col("s").is_not_null()))

    # TLS 1.3 SNI fallback (Spec §2.4): feed ssl_server_name as [dns] whenever dns_query is absent.
    if "ssl_server_name" in df.columns:
        sni = (
            pl.when(pl.col("dns_query").is_null() & pl.col("ssl_server_name").is_not_null())
            .then(pl.lit("[dns] ") + norm_dns("ssl_server_name"))
            .otherwise(None)
        )
        parts.append(df.select("window_id", s=sni).filter(pl.col("s").is_not_null()))

    if not parts:
        return pl.DataFrame(
            schema={"window_id": pl.String, "strings": pl.List(pl.String), "n_strings": pl.UInt32}
        )

    long = pl.concat(parts).group_by("window_id", "s").len()
    return (
        long.sort(["window_id", "len", "s"], descending=[False, True, False])
        .group_by("window_id", maintain_order=True)
        .agg(strings=pl.col("s").head(cap), n_strings=pl.len())
    )


def sample_events(df: pl.DataFrame, k: int, window_seconds: int = 300) -> pl.DataFrame:
    """Keep at most k events per window, evenly spaced over the window's time-ordered rows (deterministic).

    Computes true ``dt``, ``rel_t``, and ``new_resp`` BEFORE subsampling if not already attached, so ``dt``
    always reflects true inter-arrival gaps rather than subsampling stride.

    Row r of n is kept iff r == floor(i*n/k) for some integer 0 <= i < k (pure integer arithmetic, no hashing).
    """
    add: list[pl.Expr] = []
    if "dt" not in df.columns:
        add.append(pl.col("ts").diff().over("window_id").fill_null(0.0).clip(lower_bound=0.0).alias("dt"))
    if "rel_t" not in df.columns:
        slot_expr = (
            pl.col("slot") if "slot" in df.columns else (pl.col("ts") // window_seconds).cast(pl.Int64)
        )
        add.append(
            ((pl.col("ts") - (slot_expr * window_seconds).cast(pl.Float64)) / float(window_seconds))
            .clip(0.0, 1.0)
            .alias("rel_t")
        )
    if "new_resp" not in df.columns:
        add.append(pl.col("resp_h").is_first_distinct().over("window_id").alias("new_resp"))
    if add:
        df = df.with_columns(*add)

    r = pl.int_range(pl.len()).over("window_id")
    n = pl.len().over("window_id")
    i = (r * k + n - 1) // n
    keep = (n <= k) | (((i * n) // k == r) & (i < k))
    return df.filter(keep).with_columns(pos=pl.int_range(pl.len()).over("window_id").cast(pl.Int32))


def featurise(
    events: pl.DataFrame,
    networks: list[str],
    window_seconds: int = 300,
    *,
    force_local_nets: bool = False,
) -> np.ndarray:
    """Event feature matrix (float32, rows in ``events`` order); columns are ``event_feature_names()``.

    Uses ``local_resp`` when non-null (fixing UWF-ZeekData24 non-RFC1918 responder inversion) and falls back to
    ``networks`` otherwise, unless ``force_local_nets=True`` forces CIDR-based ``resp_private``.
    """
    local = local_hosts(events["resp_h"], networks) if events.height else []
    extra: list[pl.Expr] = []
    if "local_resp" in events.columns and not force_local_nets:
        extra.append(
            pl.when(pl.col("local_resp").is_not_null())
            .then(pl.col("local_resp"))
            .otherwise(pl.col("resp_h").is_in(local))
            .alias("resp_private")
        )
    else:
        extra.append(pl.col("resp_h").is_in(local).alias("resp_private"))
    if "rel_t" not in events.columns:
        slot_expr = (
            pl.col("slot") if "slot" in events.columns else (pl.col("ts") // window_seconds).cast(pl.Int64)
        )
        extra.append(
            ((pl.col("ts") - (slot_expr * window_seconds).cast(pl.Float64)) / float(window_seconds))
            .clip(0.0, 1.0)
            .alias("rel_t")
        )
    ev = events.with_columns(*extra)
    return _event_exprs_frame(ev).cast(pl.Float32).to_numpy()


def content_hashes(
    windows: pl.DataFrame,
    events: pl.DataFrame,
    feats: np.ndarray,
    image_hashes: dict[str, str] | None = None,
) -> pl.DataFrame:
    """Compute both ``content_hash`` (events + context) and ``full_content_hash`` (+ sorted strings + image digest).

    Args:
        windows: Window metadata frame with ``window_id``, ``CONTEXT``, and optional ``strings``.
        events: Sampled events aligned row-for-row with ``feats``.
        feats: Event feature matrix from ``featurise(events, ...)``.
        image_hashes: Optional mapping ``window_id -> quantized image hash`` from ``build_traffic_images``.

    Returns:
        DataFrame with ``["window_id", "content_hash", "full_content_hash"]``.
    """
    order = events.select("window_id").with_row_index("row")
    spans = order.group_by("window_id", maintain_order=True).agg(
        lo=pl.col("row").min(), hi=pl.col("row").max()
    )
    ctx = dict(zip(windows["window_id"], windows.select(CONTEXT).to_numpy().astype(np.float32), strict=True))
    str_map: dict[str, list[str]] = (
        dict(zip(windows["window_id"], windows["strings"].to_list(), strict=True))
        if "strings" in windows.columns
        else {}
    )
    img_map = image_hashes or {}
    out = []
    for wid, lo, hi in spans.iter_rows():
        h = hashlib.sha256(np.ascontiguousarray(feats[lo : hi + 1]).tobytes())
        h.update(ctx[wid].tobytes())
        c_hash = h.hexdigest()[:24]

        fh = hashlib.sha256(c_hash.encode("ascii"))
        for s in sorted(str_map.get(wid) or ()):
            fh.update(b"\x00")
            fh.update(s.encode("utf-8"))
        img_h = img_map.get(wid, "")
        if img_h:
            fh.update(b"\x01")
            fh.update(img_h.encode("ascii"))
        out.append((wid, c_hash, fh.hexdigest()[:24]))
    return pl.DataFrame(
        out,
        schema={"window_id": pl.String, "content_hash": pl.String, "full_content_hash": pl.String},
        orient="row",
    )
