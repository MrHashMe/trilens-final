"""`trilens prepare`: raw TON_IoT CSVs + string sources -> validated host-windows, splits, ledger, data reports.

Rows are processed in ``prepare_chunks`` partitions by ``slot % K``; a window lives inside one slot, and duplicate
rows share a timestamp, so every window and every duplicate pair is whole inside one partition (bounded memory).
"""

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from trilens.data import splits, strings, windows, zeek
from trilens.data.fetch import load_manifest
from trilens.data.ledger import Ledger
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json


def toniot_files(raw: Path) -> list[Path]:
    """The pinned TON_IoT network CSVs in numeric order; fails if any pinned file is missing."""
    expected = [f.name for f in load_manifest().groups["toniot"].files]
    missing = [n for n in expected if not (raw / n).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} TON_IoT files missing (run `just install`): {missing[:3]}")
    return sorted((raw / n for n in expected), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))


def line_parity(files: list[Path]) -> dict[str, dict[str, int]]:
    """Data rows per file by newline count vs by the CSV parser; a mismatch means quoting swallowed rows."""
    out = {}
    for f in files:
        with f.open("rb") as fh:
            lines = sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 24), b""))
        parsed = pl.scan_csv(f, infer_schema=False).select(pl.len()).collect().item()
        out[f.name] = {"newline_rows": lines - 1, "parsed_rows": parsed}
        if lines - 1 != parsed:
            logger.bind(file=f.name, newline_rows=lines - 1, parsed_rows=parsed).warning("CSV row-count mismatch")
    return out


def count_table(w: pl.DataFrame) -> pl.DataFrame:
    """Per family: windows, hosts, slots, event-count spread, mixed windows (before splits are frozen)."""
    return (w.with_columns(family=pl.col("family").fill_null("normal"))
            .group_by("category", "family").agg(
                windows=pl.len(), hosts=pl.col("orig_h").n_unique(), slots=pl.col("slot").n_unique(),
                events_median=pl.col("n_events").median(), events_p90=pl.col("n_events").quantile(0.9),
                events_max=pl.col("n_events").max(),
                mixed=((pl.col("n_attack") > 0) & (pl.col("n_attack") < pl.col("n_events"))).sum(),
                lt3_events=(pl.col("n_events") < 3).sum())
            .sort(["category", "windows"], descending=[False, True]))


def _ledger_windows(w: pl.DataFrame, cap: int, seed: int) -> list[str]:
    """All train attack windows plus a seeded sample of train benign windows, up to the pool allocation."""
    train = w.filter(pl.col("split") == "train")
    attack = train.filter(pl.col("category") == "attack")["window_id"].to_list()
    normal = sorted(train.filter(pl.col("category") == "normal")["window_id"].to_list())
    if len(attack) > cap:
        raise ValueError(f"{len(attack)} train attack windows exceed the window allocation {cap}")
    pick = np.random.default_rng(seed).permutation(len(normal))[: cap - len(attack)]
    return attack + [normal[i] for i in sorted(pick)]


def prepare(cfg: Config) -> dict[str, object]:
    """Build processed windows/events/strings, splits and the ledger; write data reports to outputs/data."""
    d, out_dir, proc = cfg.data, cfg.paths.outputs / "data", cfg.paths.processed
    files = toniot_files(cfg.paths.raw_toniot)
    parity = line_parity(files)
    base = zeek.scan_toniot(files).with_columns(_slot=(pl.col("ts") // d.window_seconds).cast(pl.Int64))
    rejects: Counter[str] = Counter()
    cleaning: Counter[str] = Counter()
    nulls: Counter[str] = Counter()  # missing values per canonical column, over rows that passed validation
    w_parts, ev_parts = [], []
    for j in range(d.prepare_chunks):
        part = base.filter((pl.col("_slot") % d.prepare_chunks == j) | (pl.col("_slot").is_null() & (j == 0)))
        rows, rej = zeek.split_rejects(part.drop("_slot").collect(engine="streaming"), f"toniot[{j}]")
        rejects.update(rej)
        nulls.update({**rows.null_count().row(0, named=True), "_rows": rows.height})
        if j == 0:
            zeek.check_sample(rows, 20_000, cfg.seed)
        rows, st = windows.clean_labelled(rows, d)
        cleaning.update(st)
        w, ev = windows.build_windows(rows, d)
        del rows
        hashes = windows.content_hashes(w, ev, windows.featurise(ev, d.local_networks))
        w_parts.append(w.join(hashes, on="window_id", how="left"))
        ev_parts.append(ev)
        logger.bind(chunk=j, windows=w.height, events=ev.height).info("prepare chunk done")
    w = pl.concat(w_parts).sort("window_id")
    ev = pl.concat(ev_parts).sort("window_id", "pos")

    counts = count_table(w)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts.write_csv(out_dir / "count_table.csv")
    w = splits.assign_splits(w, d)
    w, n_dup = splits.drop_cross_split_duplicates(w)
    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    in_ledger = _ledger_windows(w, cfg.ledger.windows, cfg.seed)
    ledger.register("windows", in_ledger)
    w = w.with_columns(split=pl.when((pl.col("split") == "train") & ~pl.col("window_id").is_in(in_ledger))
                       .then(pl.lit("train_unused")).otherwise(pl.col("split")))

    sset, s_stats = strings.build_string_set(cfg.paths.raw_strings, cfg.strings, cfg.seed)
    ledger.register("strings", sset.filter(pl.col("split") == "train")["id"].to_list())
    ledger.save()

    proc.mkdir(parents=True, exist_ok=True)
    w.write_parquet(proc / "windows.parquet")
    ev.write_parquet(proc / "events.parquet")
    sset.write_parquet(proc / "strings.parquet")
    table = splits.split_table(w)
    table.write_csv(out_dir / "split_sizes.csv")
    digest = hashlib.sha256(
        w.select("window_id", "split", "category", "family", "content_hash").write_csv().encode()).hexdigest()
    manifest = stamp(cfg, windows=w.height, events=ev.height, strings=sset.height, content_sha256=digest,
                     inputs={k: [f.sha256 for f in g.files] for k, g in load_manifest().groups.items()
                             if k != "modernbert"})
    write_json(proc / "manifest.json", manifest)
    n_valid = nulls.pop("_rows")
    missing = {c: {"null": n, "rate": round(n / n_valid, 4)} for c, n in sorted(nulls.items())}
    quality = stamp(cfg, rejects=dict(rejects), cleaning=dict(cleaning), line_parity=parity,
                    missing_values={"rows_validated": n_valid, "columns": missing},
                    eval_windows_identical_to_train=n_dup, strings=s_stats, content_sha256=digest,
                    ledger={"total": ledger.total(), "cap": cfg.ledger.cap})
    write_json(out_dir / "quality.json", quality)
    logger.bind(windows=w.height, events=ev.height, strings=sset.height, digest=digest[:12]).info("prepare done")
    return quality
