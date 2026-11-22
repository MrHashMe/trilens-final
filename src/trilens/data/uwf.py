"""UWF-ZeekData24 adapter (sealed cross-dataset test): written against the published 26-column CSV schema only.

The data has not been opened; the adapter is tested on synthetic rows (tests/test_uwf.py). It carries the conn view
only: the published files have no DNS/HTTP/TLS string columns. Hosts are the originators Zeek marked ``local_orig``.
"""

import os
from pathlib import Path

import polars as pl

from trilens.data.dataset import SealedSplitError
from trilens.data.schema import CANONICAL
from trilens.data.zeek import _BOOLS, _NUMERIC, _finish, _s, domain_checks

UWF_COLUMNS = [
    "community_id", "conn_state", "duration", "history", "src_ip_zeek", "src_port_zeek", "dest_ip_zeek",
    "dest_port_zeek", "local_orig", "local_resp", "missed_bytes", "orig_bytes", "orig_ip_bytes", "orig_pkts", "proto",
    "resp_bytes", "resp_ip_bytes", "resp_pkts", "service", "ts", "uid", "datetime", "label_tactic", "label_technique",
    "label_binary", "label_cve",
]
_RENAME = {"src_ip_zeek": "orig_h", "src_port_zeek": "orig_p", "dest_ip_zeek": "resp_h", "dest_port_zeek": "resp_p"}


def parse_uwf(lf: pl.LazyFrame) -> pl.LazyFrame:
    """UWF rows (all strings) -> canonical columns + ``_reject`` + ``local_orig``; one row per uid.

    The same connection is published once per tactic it was labelled with; the copy kept is the attack-labelled one
    with the alphabetically first tactic (deterministic).
    """
    lf = lf.select(UWF_COLUMNS).rename(_RENAME)
    binary = pl.col("label_binary").str.to_lowercase()
    lf = (lf.with_columns(label=pl.when(binary == "true").then(1).when(binary == "false").then(0).otherwise(None)
                          .cast(pl.Int8))
          .sort(["uid", "label", "label_tactic"], descending=[False, True, False], nulls_last=True)
          .unique(subset="uid", keep="first", maintain_order=True))
    tactic = _s("label_tactic").str.to_lowercase().str.replace_all(" ", "_")
    lf = lf.with_columns(
        family=pl.when(tactic == "none").then(None).otherwise(tactic),
        local_orig=pl.col("local_orig").str.to_lowercase() == "true",
        has_dns=pl.lit(False), has_http=pl.lit(False), has_ssl=pl.lit(False), has_weird=pl.lit(False),
        **{c: pl.lit(None, dtype=pl.String) for c in CANONICAL
           if c not in ("ts", "uid", "orig_h", "orig_p", "resp_h", "resp_p", "proto", "service", "duration",
                        "orig_bytes", "resp_bytes", "conn_state", "missed_bytes", "orig_pkts", "orig_ip_bytes",
                        "resp_pkts", "resp_ip_bytes", "label", "family", "has_dns", "has_http", "has_ssl",
                        "has_weird")},
    )
    lf = _finish(lf, _NUMERIC, _BOOLS).with_columns(**{c: _s(c) for c in ("proto", "service", "conn_state", "uid")})
    lf = lf.with_columns(_reject=pl.when(pl.col("_reject").is_null() & pl.col("label").is_null())
                         .then(pl.lit("bad_label")).otherwise(pl.col("_reject")))
    return domain_checks(lf.select([*CANONICAL, "_reject", "local_orig"]))


def scan_uwf(paths: list[Path]) -> pl.LazyFrame:
    """Lazily read UWF CSVs; refuses unless the single final test is explicitly unsealed."""
    if os.environ.get("TRILENS_UNSEAL") != "final-test":
        raise SealedSplitError("UWF-ZeekData24 is the sealed cross-dataset test (set TRILENS_UNSEAL=final-test)")
    return parse_uwf(pl.concat([pl.scan_csv(p, infer_schema=False, encoding="utf8") for p in paths]))
