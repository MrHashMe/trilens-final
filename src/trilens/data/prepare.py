"""`trilens prepare`: raw TON_IoT CSVs + CIC-IDS2017 Zeek parquets + string sources -> windows, images, splits, ledger.

Rows are processed in ``prepare_chunks`` partitions by ``slot % K``; a window lives inside one slot, and duplicate
rows share a timestamp, so every window and every duplicate pair is whole inside one partition (bounded memory).
Dual-Branch Modality-3 traffic images are computed from 100% of raw window records BEFORE ``sample_events()`` caps
windows to 256 events and BEFORE raw chunk rows are freed (Spec §2.3, §3.2).
"""

import hashlib
import os
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from trilens.data import cic, splits, strings, windows, zeek
from trilens.data.fetch import load_manifest
from trilens.data.ledger import Ledger, canonical_window_ids
from trilens.data.traffic_image import TrafficImageBatch, merge_traffic_image_batches, save_traffic_images
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json

_MODEL_GROUPS = {"modernbert", "all_minilm_l6_v2"}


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
            logger.bind(file=f.name, newline_rows=lines - 1, parsed_rows=parsed).warning(
                "CSV row-count mismatch"
            )
    return out


def count_table(w: pl.DataFrame) -> pl.DataFrame:
    """Per family: windows, hosts, slots, event-count spread, mixed windows (before splits are frozen)."""
    return (
        w.with_columns(family=pl.col("family").fill_null("normal"))
        .group_by("category", "family")
        .agg(
            windows=pl.len(),
            hosts=pl.col("orig_h").n_unique(),
            slots=pl.col("slot").n_unique(),
            events_median=pl.col("n_events").median(),
            events_p90=pl.col("n_events").quantile(0.9),
            events_max=pl.col("n_events").max(),
            mixed=((pl.col("n_attack") > 0) & (pl.col("n_attack") < pl.col("n_events"))).sum(),
            lt3_events=(pl.col("n_events") < 3).sum(),
        )
        .sort(["category", "windows", "family"], descending=[False, True, False])
    )


def _ledger_windows(w: pl.DataFrame, cap: int, seed: int) -> list[str]:
    """All train attack windows plus a seeded sample of train benign windows, up to the pool allocation."""
    train = w.filter(pl.col("split") == "train")
    attack = train.filter(pl.col("category") == "attack")["window_id"].to_list()
    normal = sorted(train.filter(pl.col("category") == "normal")["window_id"].to_list())
    if len(attack) > cap:
        raise ValueError(f"{len(attack)} train attack windows exceed the window allocation {cap}")
    if len(attack) + len(normal) <= cap:
        return sorted(attack + normal)
    pick = np.random.default_rng(seed).permutation(len(normal))[: cap - len(attack)]
    return sorted(attack + [normal[i] for i in sorted(pick)])


def prepare_cic2017(cfg: Config) -> dict[str, object] | None:
    """Build zero-shot CIC-IDS2017 windows, images, and ``outputs/data/cic_count_table.csv`` (0 ledger items)."""
    d, out_dir, proc = cfg.data, cfg.paths.outputs / "data", cfg.paths.processed
    try:
        files = cic.cic_files(cfg.paths.raw_cic2017)
    except FileNotFoundError as exc:
        logger.bind(reason=str(exc)).warning("CIC-IDS2017 raw files absent; skipping CIC zero-shot prep")
        return None

    df, rejects = cic.load_cic_zeek(files, local_nets=d.cic_local_networks, floor_1s=False)
    df = df.with_columns(_slot=(pl.col("ts") // d.window_seconds).cast(pl.Int64))
    w_parts: list[pl.DataFrame] = []
    ev_parts: list[pl.DataFrame] = []
    img_parts: list[TrafficImageBatch] = []
    for j in range(d.prepare_chunks):
        chunk = df.filter((pl.col("_slot") % d.prepare_chunks == j) & pl.col("local_orig")).drop("_slot")
        if chunk.height == 0:
            continue
        w_j, ev_j, imgs_j = windows.build_windows_with_images(chunk, d)
        del chunk
        w_parts.append(w_j)
        ev_parts.append(ev_j)
        img_parts.append(imgs_j)
    del df

    cw = pl.concat(w_parts).sort("window_id")
    cev = pl.concat(ev_parts).sort("window_id", "pos")
    cimgs = merge_traffic_image_batches(img_parts)
    ct = cic.cic_count_table(cw)
    out_dir.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    ct.write_csv(out_dir / "cic_count_table.csv")
    cw.write_parquet(proc / "cic_windows.parquet")
    cev.write_parquet(proc / "cic_events.parquet")
    save_traffic_images(proc / "cic_traffic_images.npz", cimgs)
    logger.bind(
        windows=cw.height,
        events=cev.height,
        hosts=cw["orig_h"].n_unique(),
        rejects=rejects,
    ).info("CIC-IDS2017 zero-shot windows prepared (0 ledger items)")
    return {
        "windows": cw.height,
        "events": cev.height,
        "hosts": cw["orig_h"].n_unique(),
        "rejects": rejects,
        "local_nets": list(d.cic_local_networks),
    }


def prepare(cfg: Config) -> dict[str, object]:
    """Build processed windows/events/images/strings, 15-pair dedup splits, ledger, and data reports."""
    d, out_dir, proc = cfg.data, cfg.paths.outputs / "data", cfg.paths.processed
    files = toniot_files(cfg.paths.raw_toniot)
    parity = line_parity(files)
    base = zeek.scan_toniot(files).with_columns(_slot=(pl.col("ts") // d.window_seconds).cast(pl.Int64))
    rejects: Counter[str] = Counter()
    cleaning: Counter[str] = Counter()
    nulls: Counter[str] = Counter()  # missing values per canonical column, over rows that passed validation
    w_parts: list[pl.DataFrame] = []
    ev_parts: list[pl.DataFrame] = []
    img_parts: list[TrafficImageBatch] = []

    for j in range(d.prepare_chunks):
        part = base.filter((pl.col("_slot") % d.prepare_chunks == j) | (pl.col("_slot").is_null() & (j == 0)))
        rows, rej = zeek.split_rejects(part.drop("_slot").collect(engine="streaming"), f"toniot[{j}]")
        rejects.update(rej)
        nulls.update({**rows.null_count().row(0, named=True), "_rows": rows.height})
        if j == 0:
            zeek.check_sample(rows, 20_000, cfg.seed)
        rows, st = windows.clean_labelled(rows, d)
        cleaning.update(st)
        # Build Dual-Branch View 3 images on 100% of raw rows BEFORE sample_events() and BEFORE del rows!
        w_j, ev_j, imgs_j = windows.build_windows_with_images(rows, d)
        del rows
        img_hash_map = dict(zip(imgs_j.window_ids, imgs_j.image_hashes, strict=True))
        hashes = windows.content_hashes(w_j, ev_j, windows.featurise(ev_j, d.local_networks), img_hash_map)
        w_parts.append(w_j.join(hashes, on="window_id", how="left"))
        ev_parts.append(ev_j)
        img_parts.append(imgs_j)
        logger.bind(chunk=j, windows=w_j.height, events=ev_j.height).info("prepare chunk done")

    w = pl.concat(w_parts).sort("window_id")
    ev = pl.concat(ev_parts).sort("window_id", "pos")
    merged_imgs = merge_traffic_image_batches(img_parts)

    counts = count_table(w)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts.write_csv(out_dir / "count_table.csv")

    w = splits.assign_splits(w, d, seed=cfg.seed)
    in_ledger_raw = _ledger_windows(w, cfg.ledger.windows, cfg.seed)
    w = w.with_columns(
        split=pl.when((pl.col("split") == "train") & ~pl.col("window_id").is_in(in_ledger_raw))
        .then(pl.lit("train_unused"))
        .otherwise(pl.col("split"))
    )
    w, dedup_report = splits.enforce_pairwise_dedup(w)
    collisions = splits.verify_zero_cross_split_collisions(w)
    if collisions:
        raise RuntimeError(f"15-pair cross-split deduplication invariant failed: {collisions}")

    train_wids = w.filter(pl.col("split") == "train")["window_id"].to_list()
    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    ledger.register("windows", canonical_window_ids(train_wids, dataset="toniot"))

    sset, s_stats = strings.build_string_set(cfg.paths.raw_strings, cfg.strings, cfg.seed)
    train_s = sset.filter(pl.col("split") == "train")
    base_str_ids = train_s.filter(pl.col("source") != "hard_neg")["id"].to_list()
    hneg_str_ids = train_s.filter(pl.col("source") == "hard_neg")["id"].to_list()
    ledger.register("strings", base_str_ids)
    if hneg_str_ids:
        ledger.register("hard_neg_strings", hneg_str_ids)
    if os.environ.get("TRILENS_LOCK_LEDGER") == "1":
        ledger.lock()
    ledger.save()

    proc.mkdir(parents=True, exist_ok=True)
    w.write_parquet(proc / "windows.parquet")
    ev.write_parquet(proc / "events.parquet")
    sset.write_parquet(proc / "strings.parquet")
    save_traffic_images(proc / "traffic_images.npz", merged_imgs)

    table = splits.split_table(w)
    table.write_csv(out_dir / "split_sizes.csv")
    hfm = splits.host_family_matrix(w)
    hfm.write_csv(out_dir / "host_family_matrix.csv")

    cic_stats = prepare_cic2017(cfg)

    digest = hashlib.sha256(
        w.select("window_id", "split", "category", "family", "content_hash", "full_content_hash")
        .write_csv()
        .encode()
    ).hexdigest()
    manifest = stamp(
        cfg,
        windows=w.height,
        events=ev.height,
        strings=sset.height,
        traffic_images=len(merged_imgs.window_ids),
        content_sha256=digest,
        inputs={
            k: [f.sha256 for f in g.files]
            for k, g in load_manifest().groups.items()
            if k not in _MODEL_GROUPS
        },
    )
    write_json(proc / "manifest.json", manifest)

    n_valid = nulls.pop("_rows")
    missing = {c: {"null": n, "rate": round(n / n_valid, 4)} for c, n in sorted(nulls.items())}
    moved_by = dedup_report["moved_by_target"]
    heldout_hosts = splits.heldout_normal_hosts(w)
    quality = stamp(
        cfg,
        rejects=dict(rejects),
        cleaning=dict(cleaning),
        line_parity=parity,
        missing_values={"rows_validated": n_valid, "columns": missing},
        eval_windows_identical_to_train=moved_by.get("dup_of_train", 0) if isinstance(moved_by, dict) else 0,
        dedup_total_moved=dedup_report["total_moved"],
        dedup_moved_by_target=dedup_report["moved_by_target"],
        cross_split_dup_matrix=dedup_report["cross_split_dup_matrix"],
        unique_content_hash_rate=dedup_report["unique_content_hash_rate"],
        heldout_normal_hosts=heldout_hosts,
        heldout_normal_hosts_count=len(heldout_hosts),
        strings=s_stats,
        cic2017=cic_stats,
        content_sha256=digest,
        ledger={
            "total": ledger.total(),
            "planned_supervised_cap": cfg.ledger.planned_supervised,
            "cap": cfg.ledger.cap,
            "locked": ledger.locked,
            "counts": {p: len(v) for p, v in sorted(ledger.items.items())},
        },
    )
    write_json(out_dir / "quality.json", quality)
    logger.bind(
        windows=w.height,
        events=ev.height,
        strings=sset.height,
        ledger_total=ledger.total(),
        digest=digest[:12],
    ).info("prepare done")
    return quality


def refresh_strings(cfg: Config) -> dict[str, object]:
    """Rebuild ``strings.parquet`` and monotonically append new ``hard_neg_strings`` to ``outputs/ledger.json``.

    Preserves ``windows.parquet``, ``events.parquet``, and ``traffic_images.npz`` byte-identically so TON_IoT
    splits remain unchanged between v1.0.0 and v1.1.0.
    """
    proc = cfg.paths.processed
    out_dir = cfg.paths.outputs / "data"
    sset, s_stats = strings.build_string_set(cfg.paths.raw_strings, cfg.strings, cfg.seed)
    train_s = sset.filter(pl.col("split") == "train")
    base_str_ids = sorted(train_s.filter(pl.col("source") != "hard_neg")["id"].to_list())
    hneg_str_ids = sorted(train_s.filter(pl.col("source") == "hard_neg")["id"].to_list())

    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    if ledger.items.get("strings") and sorted(ledger.items["strings"]) != base_str_ids:
        raise RuntimeError("base string ledger IDs drifted during refresh_strings; refusing swap")
    if not ledger.items.get("strings"):
        ledger.register("strings", base_str_ids)
    added = ledger.add("hard_neg_strings", hneg_str_ids)
    ledger.lock()
    ledger.save()

    proc.mkdir(parents=True, exist_ok=True)
    sset.write_parquet(proc / "strings.parquet")

    manifest_p = proc / "manifest.json"
    if manifest_p.is_file():
        import json

        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        manifest["strings"] = sset.height
        manifest.update(stamp(cfg))
        write_json(manifest_p, manifest)

    quality_p = out_dir / "quality.json"
    quality: dict[str, object] = {}
    if quality_p.is_file():
        import json

        quality = json.loads(quality_p.read_text(encoding="utf-8"))
    quality["strings"] = s_stats
    quality["ledger"] = {
        "total": ledger.total(),
        "planned_supervised_cap": cfg.ledger.planned_supervised,
        "cap": cfg.ledger.cap,
        "locked": ledger.locked,
        "counts": {p: len(v) for p, v in sorted(ledger.items.items())},
    }
    quality.update(stamp(cfg))
    write_json(quality_p, quality)
    logger.bind(
        strings=sset.height,
        hard_neg_added=added,
        ledger_total=ledger.total(),
        cap=cfg.ledger.cap,
    ).info("strings refreshed (windows.parquet untouched)")
    return quality
