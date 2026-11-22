"""`trilens samples`: demo inputs rebuilt from the raw TON_IoT CSVs as native Zeek logs (derived data, not committed).

Only validation windows are used: never the held-out test families, the held-out benign service, a test split or
UWF. The rows go through the same validation and cleaning as training, then are written as Zeek TSV logs without
labels; the labels go to a separate file so the demo can be checked against them.
"""

import json
from pathlib import Path

import polars as pl
from loguru import logger

from trilens.data import windows, zeek
from trilens.data.dataset import load_windows
from trilens.data.prepare import toniot_files
from trilens.evaluation.calibration import softmax
from trilens.pipeline.triage import Scorer, decide, load_thresholds
from trilens.utils.config import Config

PER_GROUP = {"normal": 6}  # other validation groups (each known family, the validation-only family): 2 each
ABSTAIN_PER_REASON = 3


def pick_windows(w: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Deterministic choice of validation windows: 6 normal (half with strings), 2 per attack group."""
    val = w.filter(pl.col("split") == "val").sort("window_id")
    picks = []
    for (group,), g in val.group_by("group", maintain_order=True):
        n = PER_GROUP.get(str(group), 2)
        if group == "normal":
            with_s, without = g.filter(pl.col("n_strings") > 0), g.filter(pl.col("n_strings") == 0)
            picks += [with_s.sample(n // 2, seed=seed), without.sample(n - n // 2, seed=seed)]
        else:
            picks.append(g.sample(min(n, g.height), seed=seed))
    return pl.concat(picks).sort("window_id")


def pick_abstentions(cfg: Config, w: pl.DataFrame) -> pl.DataFrame:
    """Validation windows the released model and thresholds send to anomalous: the first 3 per reason code."""
    th = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    va = load_windows(cfg, ("val",), purpose="demo samples")
    s = scorer.string_scores([list(x or []) for x in va.meta["strings"].to_list()])
    verdict, reason, _ = decide(softmax(scorer.conn_logits(va), th.temperature), s, scorer.rule_hits(va), th.theta,
                                th.tau_m, th.tau_s)
    ids = (va.meta.select("window_id").with_columns(reason=pl.Series(reason.astype(str)))
           .filter(pl.Series(verdict == "anomalous")).group_by("reason", maintain_order=True)
           .head(ABSTAIN_PER_REASON)["window_id"])
    return w.filter(pl.col("window_id").is_in(ids.implode())).sort("window_id")


def built(cfg: Config) -> bool:
    """True when both demo sets exist."""
    return all((cfg.paths.samples / "zeek" / n / "conn.log").exists() for n in ("val_mix", "val_abstain"))


def build_all(cfg: Config) -> list[Path]:
    """Both demo sets: a fixed validation mix, and validation windows the released model abstains on."""
    w = pl.read_parquet(cfg.paths.processed / "windows.parquet")
    return [build_samples(cfg, "val_mix", pick_windows(w, cfg.seed)),
            build_samples(cfg, "val_abstain", pick_abstentions(cfg, w))]


def build_samples(cfg: Config, name: str, picks: pl.DataFrame) -> Path:
    """Write samples/zeek/<name>/{conn,dns,http,ssl,weird}.log and samples/zeek/<name>.labels.json."""
    if (picks["split"] != "val").any():
        raise RuntimeError("demo samples must come from the validation split only")
    ws = cfg.data.window_seconds
    rows = (zeek.scan_toniot(toniot_files(cfg.paths.raw_toniot))
            .with_columns(slot=(pl.col("ts") // ws).cast(pl.Int64))
            .join(picks.select("orig_h", "slot").lazy(), on=["orig_h", "slot"], how="semi")
            .drop("slot").collect(engine="streaming"))
    rows, _ = zeek.split_rejects(rows, "samples")
    rows, _ = windows.clean_labelled(rows, cfg.data)
    out = cfg.paths.samples / "zeek" / name
    zeek.write_zeek(rows.with_columns(label=pl.lit(None, dtype=pl.Int8), family=pl.lit(None, dtype=pl.String)), out)
    labels = picks.select("window_id", "group", "category", "family", "n_events", "n_strings").to_dicts()
    (out.parent / f"{name}.labels.json").write_text(json.dumps(labels, indent=1) + "\n", encoding="utf-8", newline="\n")
    logger.bind(windows=len(labels), rows=rows.height, out=str(out)).info("demo samples written")
    return out
