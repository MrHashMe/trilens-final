"""Open-world, time-ordered splits with embargo, held-out families/service, and cross-split duplicate removal.

Each group is cut on its own time axis (whole slots only, so a window never straddles splits); the first
``embargo_slots`` slots after every cut are dropped. Host-disjoint splits are impossible on TON_IoT (13 attacker
hosts), so test intervals use a cluster bootstrap over host x hour instead (docs/decisions.md D-SPLIT).
"""

import polars as pl
from loguru import logger

from trilens.utils.config import DataConfig

SPLITS = ("train", "val", "report_test", "sealed_test")
EVAL_SPLITS = ("val", "report_test", "sealed_test")


def _time_cut(g: pl.DataFrame, names: tuple[str, ...], fracs: tuple[float, ...], embargo: int) -> pl.DataFrame:
    """Assign names to consecutive slot blocks holding ``fracs`` of the group's windows, then embargo cut edges."""
    per_slot = g.group_by("slot").len().sort("slot")
    total = per_slot["len"].sum()
    start = (per_slot["len"].cum_sum() - per_slot["len"]) / total
    edges = [sum(fracs[: i + 1]) for i in range(len(fracs) - 1)]
    idx = pl.Series([0] * per_slot.height)
    for e in edges:
        idx = idx + (start >= e).cast(pl.Int64)
    per_slot = per_slot.with_columns(split=pl.Series([names[i] for i in idx]))
    first = per_slot.group_by("split").agg(pl.col("slot").min().alias("first"))
    cut_starts = [r["first"] for r in first.iter_rows(named=True) if r["split"] != names[0]]
    embargoed = pl.any_horizontal(
        [(pl.col("slot") >= s) & (pl.col("slot") < s + embargo) for s in cut_starts]) if cut_starts else pl.lit(False)
    out = g.join(per_slot.select("slot", "split"), on="slot", how="left")
    return out.with_columns(split=pl.when(embargoed).then(pl.lit("embargo")).otherwise(pl.col("split")))


def assign_splits(windows: pl.DataFrame, cfg: DataConfig) -> pl.DataFrame:
    """Add ``split`` and ``group`` columns to labelled windows.

    Groups: known attack families and ordinary benign traffic get train/val/report_test/sealed_test; the validation
    family goes wholly to val; held-out families and the held-out benign service go to report_test/sealed_test only.
    Ambiguous windows (0 < attack fraction < threshold) are excluded and counted.
    """
    f = cfg.split_fractions
    four = (SPLITS, (f["train"], f["val"], f["report_test"], f["sealed_test"]))
    two = (("report_test", "sealed_test"), (0.5, 0.5))
    w = windows.with_columns(
        group=pl.when(pl.col("category") == "ambiguous").then(pl.lit("ambiguous"))
        .when((pl.col("category") == "normal") & (pl.col("dominant_service") == cfg.heldout_service))
        .then(pl.lit(f"normal:{cfg.heldout_service}"))
        .when(pl.col("category") == "normal").then(pl.lit("normal"))
        .otherwise(pl.lit("attack:") + pl.col("family"))
    )
    parts = []
    for (group,), g in w.group_by("group", maintain_order=True):
        fam = str(group).removeprefix("attack:")
        if group == "ambiguous":
            parts.append(g.with_columns(split=pl.lit("excluded_ambiguous")))
        elif group == "normal" or fam in cfg.known_families:
            parts.append(_time_cut(g, *four, cfg.embargo_slots))
        elif fam == cfg.validation_family:
            parts.append(g.with_columns(split=pl.lit("val")))
        elif group == f"normal:{cfg.heldout_service}" or fam in cfg.heldout_families:
            parts.append(_time_cut(g, *two, cfg.embargo_slots))
        else:
            parts.append(g.with_columns(split=pl.lit("excluded_family")))
    return pl.concat(parts).sort("window_id")


def drop_cross_split_duplicates(windows: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Move evaluation windows whose content hash also occurs in train to ``dup_of_train`` (leakage guard)."""
    train_hashes = windows.filter(pl.col("split") == "train")["content_hash"].unique()
    dup = pl.col("split").is_in(EVAL_SPLITS) & pl.col("content_hash").is_in(train_hashes.implode())
    n = windows.select(dup.sum()).item()
    if n:
        logger.bind(windows=n).info("evaluation windows identical to a train window moved to dup_of_train")
    return windows.with_columns(split=pl.when(dup).then(pl.lit("dup_of_train")).otherwise(pl.col("split"))), n


def split_table(windows: pl.DataFrame) -> pl.DataFrame:
    """Window counts per group x split (the report's split-size table), columns in pipeline order."""
    t = (windows.group_by("group", "split").len()
         .pivot(on="split", index="group", values="len").fill_null(0).sort("group"))
    order = ["train", "train_unused", "val", "report_test", "sealed_test", "embargo", "dup_of_train",
             "excluded_ambiguous", "excluded_family"]
    return t.select("group", *[c for c in order if c in t.columns], *sorted(set(t.columns) - {"group", *order}))
