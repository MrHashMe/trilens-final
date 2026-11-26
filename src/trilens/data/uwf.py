"""UWF-ZeekData24 adapter (sealed cross-dataset test): written against the published 26-column schema.

The dataset is never opened during development; the adapter is tested on synthetic rows
(``tests/test_guards.py``). It carries the conn + image views (no DNS/HTTP/TLS string columns).
Fixes all three intermediate UWF bugs (Spec §2.4):
1. Preserves ``local_orig`` in canonical columns so campus ``143.88.x.x`` hosts are kept by ``build_windows``.
2. Preserves ``local_resp`` in canonical columns so internal campus responders get ``resp_private=True``.
3. Wires sealed-access guard + ``log_test_access(cfg, "uwf_zeekdata24", purpose)`` into :func:`scan_uwf`.
"""

import os
from pathlib import Path

import polars as pl

from trilens.data.dataset import SealedSplitError, log_test_access, require_sealed_access
from trilens.data.schema import CANONICAL
from trilens.data.zeek import _NUMERIC, _finish, _s, domain_checks
from trilens.utils.config import Config

UWF_COLUMNS = [
    "community_id",
    "conn_state",
    "duration",
    "history",
    "src_ip_zeek",
    "src_port_zeek",
    "dest_ip_zeek",
    "dest_port_zeek",
    "local_orig",
    "local_resp",
    "missed_bytes",
    "orig_bytes",
    "orig_ip_bytes",
    "orig_pkts",
    "proto",
    "resp_bytes",
    "resp_ip_bytes",
    "resp_pkts",
    "service",
    "ts",
    "uid",
    "datetime",
    "label_tactic",
    "label_technique",
    "label_binary",
    "label_cve",
]
_RENAME = {
    "src_ip_zeek": "orig_h",
    "src_port_zeek": "orig_p",
    "dest_ip_zeek": "resp_h",
    "dest_port_zeek": "resp_p",
}
_UWF_BOOLS = [
    "local_orig",
    "local_resp",
    "dns_AA",
    "dns_RD",
    "dns_RA",
    "dns_rejected",
    "ssl_resumed",
    "ssl_established",
    "weird_notice",
]
_UWF_PRESENT = {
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
    "label",
    "family",
    "has_dns",
    "has_http",
    "has_ssl",
    "has_weird",
}


def parse_uwf(lf: pl.LazyFrame) -> pl.LazyFrame:
    """UWF rows (string or typed columns) -> canonical columns + ``_reject``; one row per uid.

    The same connection is published once per tactic it was labelled with; the copy kept is the attack-labelled one
    with the alphabetically first tactic (deterministic). Preserves both ``local_orig`` and ``local_resp`` as
    canonical booleans so campus ``143.88.x.x`` originators and responders survive windowing and featurisation.
    """
    lf = lf.select(UWF_COLUMNS).rename(_RENAME)
    binary = pl.col("label_binary").cast(pl.String).str.strip_chars().str.to_lowercase()
    lf = (
        lf.with_columns(
            label=pl.when(binary.is_in(["true", "1", "t"]))
            .then(1)
            .when(binary.is_in(["false", "0", "f"]))
            .then(0)
            .otherwise(None)
            .cast(pl.Int8),
            **{
                bcol: pl.when(
                    pl.col(bcol)
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase()
                    .is_in(["true", "1", "t"])
                )
                .then(pl.lit("T"))
                .when(
                    pl.col(bcol)
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase()
                    .is_in(["false", "0", "f"])
                )
                .then(pl.lit("F"))
                .otherwise(pl.col(bcol).cast(pl.String))
                for bcol in ("local_orig", "local_resp")
            },
        )
        .sort(["uid", "label", "label_tactic"], descending=[False, True, False], nulls_last=True)
        .unique(subset="uid", keep="first", maintain_order=True)
    )
    tactic = _s("label_tactic").str.to_lowercase().str.replace_all(" ", "_")
    missing_cols = {c: pl.lit(None, dtype=pl.String) for c in CANONICAL if c not in _UWF_PRESENT}
    lf = lf.with_columns(
        family=pl.when(tactic == "none").then(None).otherwise(tactic),
        has_dns=pl.lit(False),
        has_http=pl.lit(False),
        has_ssl=pl.lit(False),
        has_weird=pl.lit(False),
        **missing_cols,
    )
    lf = _finish(lf, _NUMERIC, _UWF_BOOLS).with_columns(
        **{c: _s(c) for c in ("proto", "service", "conn_state", "uid")}
    )
    lf = lf.with_columns(
        _reject=pl.when(pl.col("_reject").is_null() & pl.col("label").is_null())
        .then(pl.lit("bad_label"))
        .otherwise(pl.col("_reject"))
    )
    return domain_checks(lf.select([*CANONICAL, "_reject"]))


def scan_uwf(
    paths: list[Path],
    cfg: Config | None = None,
    purpose: str = "final-evaluation",
    *,
    check_clean_tree: bool = True,
    repo_root: Path | None = None,
) -> pl.LazyFrame:
    """Lazily read UWF-ZeekData24 CSV/Parquet files; enforces sealed guard and logs access.

    Args:
        paths: List of UWF CSV or Parquet files.
        cfg: Optional TriLens config; when provided, enforces ``sealed_receipt.json`` / clean-tree
            final-unseal guard and appends an audit record via :func:`log_test_access`.
        purpose: Human-readable reason logged to ``test_access.jsonl`` or ``repro_access.jsonl``.
        check_clean_tree: Require empty ``git status --porcelain`` on initial final unseal.
        repo_root: Optional git root override for clean-tree check.
    """
    if cfg is not None:
        mode = require_sealed_access(
            cfg,
            "uwf_zeekdata24",
            check_clean_tree=check_clean_tree,
            repo_root=repo_root,
        )
        log_test_access(cfg, "uwf_zeekdata24", purpose, mode=mode)
    elif os.environ.get("TRILENS_UNSEAL") != "final-test":
        raise SealedSplitError(
            "UWF-ZeekData24 is the sealed cross-dataset test (set TRILENS_UNSEAL=final-test)"
        )

    frames = []
    for p in paths:
        if p.suffix.lower() == ".parquet":
            frames.append(pl.scan_parquet(p))
        else:
            frames.append(pl.scan_csv(p, infer_schema=False, encoding="utf8"))
    return parse_uwf(pl.concat(frames))
