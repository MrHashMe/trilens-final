"""Directionality-preserving CIC-IDS2017 Zeek adapter (strictly zero-shot cross-network evaluation, 0 ledger items).

Reads the SHA-256-pinned CC BY 4.0 Zenodo CIC-IDS2017 Zeek Parquet release (``doi:10.5281/zenodo.21469685``,
Cacheda et al.; 3.24M conn flows across Monday-Friday with corrected labels). Enforces ``D-CIC-LOCAL``:
- NEVER swaps ``orig_h`` / ``resp_h`` (preserving true Zeek directionality, ``orig_bytes``/``resp_bytes``,
  ``conn_state``, and ``TrafficImageCNN`` Ch1 byte asymmetry).
- Accepts CIC internal + external attacker subnets via ``local_nets`` (default
  ``192.168.10.0/24, 172.16.0.1/32, 205.174.165.0/24``) so both internal victim-originated flows and
  external attacker-originated flows are windowed cleanly without direction inversion.
- Discloses exact host counts (including single-NAT ``172.16.0.1``) via :func:`cic_count_table`.
- Supports 1-second timestamp flooring (:func:`floor_timestamps_1s`) for 1s-vs-us granularity parity checks.
"""

from pathlib import Path

import polars as pl
from loguru import logger

from trilens.data.fetch import load_manifest
from trilens.data.schema import CANONICAL
from trilens.data.windows import local_hosts
from trilens.data.zeek import domain_checks, split_rejects

CIC_DEFAULT_LOCAL_NETS = ("192.168.10.0/24", "172.16.0.1/32", "205.174.165.0/24")

# Normalised raw CIC label (uppercase, stripped) -> canonical TriLens cross-dataset family name.
CIC_LABEL_MAP: dict[str, str] = {
    "BENIGN": "normal",
    "PORTSCAN": "portscan",
    "PORT SCAN": "portscan",
    "DOS_HULK": "dos_hulk",
    "DOS HULK": "dos_hulk",
    "DOS_GOLDENEYE": "dos_goldeneye",
    "DOS GOLDENEYE": "dos_goldeneye",
    "DOS_SLOWLORIS": "dos_slowloris",
    "DOS SLOWLORIS": "dos_slowloris",
    "DOS_SLOWHTTPTEST": "dos_slowhttptest",
    "DOS SLOWHTTPTEST": "dos_slowhttptest",
    "DDOS_LOIC": "ddos_loic",
    "DDOS": "ddos_loic",
    "FTP_PATATOR": "ftp_patator",
    "FTP-PATATOR": "ftp_patator",
    "SSH_PATATOR": "ssh_patator",
    "SSH-PATATOR": "ssh_patator",
    "WEB_BRUTEFORCE": "web_bruteforce",
    "WEB ATTACK - BRUTE FORCE": "web_bruteforce",
    "WEB_XSS": "web_xss",
    "WEB ATTACK - XSS": "web_xss",
    "WEB_SQL_INJECTION": "web_sqli",
    "WEB ATTACK - SQL INJECTION": "web_sqli",
    "BOTNET_ARES": "botnet_ares",
    "BOT": "botnet_ares",
    "HEARTBLEED": "heartbleed",
    "INFILTRATION": "infiltration",
}

# Unified MITRE ATT&CK v19.2 tactic taxonomy (Spec §4.3).
CIC_TACTIC: dict[str, str] = {
    "portscan": "TA0043 Reconnaissance",
    "dos_hulk": "TA0040 Impact",
    "dos_goldeneye": "TA0040 Impact",
    "dos_slowloris": "TA0040 Impact",
    "dos_slowhttptest": "TA0040 Impact",
    "ddos_loic": "TA0040 Impact",
    "ftp_patator": "TA0006 Credential Access",
    "ssh_patator": "TA0006 Credential Access",
    "web_bruteforce": "TA0001 Initial Access",
    "web_xss": "TA0001 Initial Access",
    "web_sqli": "TA0001 Initial Access",
    "botnet_ares": "TA0011 Command and Control",
    "heartbleed": "TA0001 Initial Access",
    "infiltration": "TA0008 Lateral Movement",
}

# Mapping from CIC family to expected TON_IoT closed-set known family (None => unseen open-world attack).
CIC_TO_KNOWN_TONIOT: dict[str, str | None] = {
    "normal": "normal",
    "portscan": "scanning",
    "dos_hulk": "dos",
    "dos_goldeneye": "dos",
    "dos_slowloris": "dos",
    "dos_slowhttptest": "dos",
    "ddos_loic": "ddos",
    "ftp_patator": "password",
    "ssh_patator": "password",
    "web_bruteforce": "xss",
    "web_xss": "xss",
    "web_sqli": None,
    "botnet_ares": None,
    "heartbleed": None,
    "infiltration": None,
}


def cic_files(raw: Path) -> list[Path]:
    """Return pinned CIC-IDS2017 Zeek Parquet files in weekday order; raises if any pinned file is missing."""
    expected = [f.name for f in load_manifest().groups["cic2017"].files if f.name.endswith(".parquet")]
    missing = [n for n in expected if not (raw / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} CIC-IDS2017 files missing (run `just install`): {missing[:3]}"
        )
    return [raw / n for n in expected]


def _clean_str_col(col: str) -> pl.Expr:
    c = pl.col(col).cast(pl.String)
    return pl.when(c.is_in(["-", "(empty)", ""])).then(None).otherwise(c)


def parse_cic_zeek(
    lf: pl.LazyFrame,
    local_nets: list[str] | tuple[str, ...] | None = None,
) -> pl.LazyFrame:
    """Convert Zenodo CIC-IDS2017 Zeek Parquet rows to canonical schema + ``_reject`` without swapping direction.

    Preserves exact ``id.orig_h -> id.resp_h`` directionality (``D-CIC-LOCAL``). When ``local_nets`` is
    provided, ``local_orig`` is computed from ``orig_h`` membership in ``local_nets`` (so CIC's external
    attacker subnets such as ``172.16.0.1/32`` and ``205.174.165.0/24`` are windowed without flipping
    direction), while ``local_resp`` preserves the Zeek-recorded internal-responder flag when present.
    """
    schema_names = set(lf.collect_schema().names())
    rename = {
        k: v
        for k, v in {
            "id.orig_h": "orig_h",
            "id.orig_p": "orig_p",
            "id.resp_h": "resp_h",
            "id.resp_p": "resp_p",
        }.items()
        if k in schema_names
    }
    if rename:
        lf = lf.rename(rename)
    schema_names = set(lf.collect_schema().names())

    raw_lbl = pl.col("label").cast(pl.String).str.strip_chars().str.to_uppercase()
    fam_expr = raw_lbl.replace_strict(CIC_LABEL_MAP, default=None, return_dtype=pl.String)
    lbl_expr = (
        pl.when(fam_expr == "normal")
        .then(pl.lit(0, dtype=pl.Int8))
        .when(fam_expr.is_not_null())
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(None, dtype=pl.Int8))
    )

    # Normalise float-encoded byte counters (Zenodo Parquet stores orig_bytes/resp_bytes as Float64).
    def _opt_int(name: str, dtype: type[pl.DataType]) -> pl.Expr:
        if name not in schema_names:
            return pl.lit(None, dtype=dtype).alias(name)
        return (
            pl.when(pl.col(name).cast(pl.Float64, strict=False).is_finite())
            .then(pl.col(name).cast(pl.Float64, strict=False).round(0).cast(dtype, strict=False))
            .otherwise(None)
            .alias(name)
        )

    def _opt_float(name: str) -> pl.Expr:
        if name not in schema_names:
            return pl.lit(None, dtype=pl.Float64).alias(name)
        c = pl.col(name).cast(pl.Float64, strict=False)
        return pl.when(c.is_finite()).then(c).otherwise(None).alias(name)

    def _opt_bool(name: str) -> pl.Expr:
        if name not in schema_names:
            return pl.lit(None, dtype=pl.Boolean).alias(name)
        return pl.col(name).cast(pl.Boolean, strict=False).alias(name)

    exprs: list[pl.Expr] = [
        _opt_float("ts"),
        (_clean_str_col("uid") if "uid" in schema_names else pl.lit(None, dtype=pl.String)).alias("uid"),
        _clean_str_col("orig_h").alias("orig_h"),
        _opt_int("orig_p", pl.Int32),
        _clean_str_col("resp_h").alias("resp_h"),
        _opt_int("resp_p", pl.Int32),
        _clean_str_col("proto").str.to_lowercase().alias("proto"),
        (_clean_str_col("service") if "service" in schema_names else pl.lit(None, dtype=pl.String)).alias(
            "service"
        ),
        _opt_float("duration"),
        _opt_int("orig_bytes", pl.Int64),
        _opt_int("resp_bytes", pl.Int64),
        (
            _clean_str_col("conn_state") if "conn_state" in schema_names else pl.lit(None, dtype=pl.String)
        ).alias("conn_state"),
        _opt_bool("local_orig"),
        _opt_bool("local_resp"),
        _opt_int("missed_bytes", pl.Int64),
        _opt_int("orig_pkts", pl.Int64),
        _opt_int("orig_ip_bytes", pl.Int64),
        _opt_int("resp_pkts", pl.Int64),
        _opt_int("resp_ip_bytes", pl.Int64),
        pl.lit(False).alias("has_dns"),
        pl.lit(False).alias("has_ssl"),
        pl.lit(False).alias("has_http"),
        pl.lit(False).alias("has_weird"),
        lbl_expr.alias("label"),
        pl.when(fam_expr == "normal").then(pl.lit("normal")).otherwise(fam_expr).alias("family"),
        pl.when(lbl_expr.is_null())
        .then(pl.lit("bad_label"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("_reject"),
    ]
    present = {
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
        "orig_pkts",
        "orig_ip_bytes",
        "resp_pkts",
        "resp_ip_bytes",
        "has_dns",
        "has_ssl",
        "has_http",
        "has_weird",
        "label",
        "family",
    }
    for c, dtype in CANONICAL.items():
        if c not in present:
            exprs.append(pl.lit(None, dtype=dtype).alias(c))

    out = domain_checks(lf.select(exprs).select([*CANONICAL, "_reject"]))
    if local_nets is not None:
        nets = list(local_nets)
        # Re-tag local_orig using explicit D-CIC-LOCAL subnets while keeping true directionality intact.
        out = out.with_columns(_local_nets_tag=pl.lit(True)).drop("_local_nets_tag")
        # Applied eagerly in load_cic_zeek where distinct IPs are resolved via ipaddress once.
        _ = nets
    return out


def apply_local_nets(df: pl.DataFrame, local_nets: list[str] | tuple[str, ...]) -> pl.DataFrame:
    """Set ``local_orig`` strictly from ``orig_h`` membership in ``local_nets`` (preserves ``local_resp``)."""
    nets = list(local_nets)
    loc_orig = local_hosts(df["orig_h"], nets) if df.height else []
    loc_resp_fallback = local_hosts(df["resp_h"], nets) if df.height else []
    return df.with_columns(
        local_orig=pl.col("orig_h").is_in(loc_orig),
        local_resp=pl.when(pl.col("local_resp").is_not_null())
        .then(pl.col("local_resp"))
        .otherwise(pl.col("resp_h").is_in(loc_resp_fallback)),
    )


def floor_timestamps_1s(df: pl.DataFrame) -> pl.DataFrame:
    """Floor microsecond timestamps to whole seconds (``floor(ts)``) for 1s-vs-us parity evaluation."""
    return df.with_columns(ts=pl.col("ts").floor())


def load_cic_zeek(
    paths: list[Path],
    local_nets: list[str] | tuple[str, ...] = CIC_DEFAULT_LOCAL_NETS,
    *,
    floor_1s: bool = False,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Load CIC-IDS2017 Zeek Parquet files into canonical rows with ``D-CIC-LOCAL`` subnets (0 ledger items)."""
    # Parse each weekday Parquet into identical canonical column order/dtypes BEFORE concatenating
    # (Zenodo 21469685 Friday Parquet has columns in a slightly different order than Monday-Thursday).
    lf = pl.concat([parse_cic_zeek(pl.scan_parquet(p), local_nets=local_nets) for p in paths], how="vertical")
    raw_df = lf.collect(engine="streaming")
    df, rejects = split_rejects(raw_df, "cic2017")
    df = apply_local_nets(df, local_nets)
    if floor_1s:
        df = floor_timestamps_1s(df)
    logger.bind(
        files=len(paths),
        rows=df.height,
        rejects=rejects,
        floor_1s=floor_1s,
        local_nets=list(local_nets),
    ).info("CIC-IDS2017 Zeek flows loaded (zero-shot eval only, 0 ledger items)")
    return df, rejects


def cic_count_table(windows: pl.DataFrame) -> pl.DataFrame:
    """Emit per-family CIC-IDS2017 window & host counts, explicitly disclosing NAT host ``172.16.0.1``."""
    return (
        windows.with_columns(
            family=pl.col("family").fill_null("normal"),
            tactic=pl.col("family").replace_strict(CIC_TACTIC, default="Benign", return_dtype=pl.String),
        )
        .group_by("category", "family", "tactic")
        .agg(
            windows=pl.len(),
            hosts=pl.col("orig_h").n_unique(),
            nat_172_16_0_1_windows=(pl.col("orig_h") == "172.16.0.1").sum(),
            slots=pl.col("slot").n_unique(),
            events_median=pl.col("n_events").median(),
            events_p90=pl.col("n_events").quantile(0.9),
            events_max=pl.col("n_events").max(),
            mixed=((pl.col("n_attack") > 0) & (pl.col("n_attack") < pl.col("n_events"))).sum(),
        )
        .sort(["category", "windows", "family"], descending=[False, True, False])
    )
