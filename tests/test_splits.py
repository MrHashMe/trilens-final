import json

import numpy as np
import polars as pl
import pytest
from conftest import needs_data, rows

from trilens.data import zeek
from trilens.data.dataset import SealedSplitError, load_windows, window_set
from trilens.data.splits import EVAL_SPLITS, assign_splits, drop_cross_split_duplicates
from trilens.data.windows import (
    CONTEXT,
    build_windows,
    clean_labelled,
    content_hashes,
    event_feature_names,
    featurise,
    sample_events,
)


def _windows(cfg) -> pl.DataFrame:
    """Synthetic labelled windows: per group, one window per slot over 200 slots."""
    groups = [("normal", None, "dns"), ("normal", None, "http"), *[("attack", f, "-") for f in
              [*cfg.data.known_families, cfg.data.validation_family, *cfg.data.heldout_families, "mitm"]],
              ("ambiguous", "ddos", "-")]
    out = []
    for gi, (cat, fam, svc) in enumerate(groups):
        for slot in range(200):
            out.append({"window_id": f"192.168.1.{gi}|{slot}", "slot": slot, "category": cat, "family": fam,
                        "dominant_service": svc, "content_hash": f"h{gi}-{slot}"})
    return pl.DataFrame(out, infer_schema_length=None)


def test_split_design(cfg):
    w = assign_splits(_windows(cfg), cfg.data)
    by = {g: set(d["split"]) for (g,), d in w.group_by("group")}
    for fam in cfg.data.heldout_families:
        assert by[f"attack:{fam}"] <= {"report_test", "sealed_test", "embargo"}
    assert by[f"normal:{cfg.data.heldout_service}"] <= {"report_test", "sealed_test", "embargo"}
    assert by[f"attack:{cfg.data.validation_family}"] == {"val"}
    assert by["ambiguous"] == {"excluded_ambiguous"} and by["attack:mitm"] == {"excluded_family"}
    for g in ["normal", *[f"attack:{f}" for f in cfg.data.known_families]]:
        d = w.filter(pl.col("group") == g)
        assert by[g] == {"train", "val", "report_test", "sealed_test", "embargo"}
        last = {s: d.filter(pl.col("split") == s)["slot"] for s in ("train", "val", "report_test", "sealed_test")}
        assert last["train"].max() < last["val"].min() < last["val"].max() < last["report_test"].min()
        assert last["report_test"].max() < last["sealed_test"].min()  # time-ordered, never interleaved
        assert d.filter(pl.col("split") == "embargo").height == 3 * cfg.data.embargo_slots


def test_cross_split_duplicates_moved(cfg):
    w = assign_splits(_windows(cfg), cfg.data)
    train_hash = w.filter(pl.col("split") == "train")["content_hash"][0]
    victim = w.filter(pl.col("split") == "report_test")["window_id"][0]
    w = w.with_columns(content_hash=pl.when(pl.col("window_id") == victim).then(pl.lit(train_hash))
                       .otherwise(pl.col("content_hash")))
    out, n = drop_cross_split_duplicates(w)
    assert n == 1 and out.filter(pl.col("window_id") == victim)["split"][0] == "dup_of_train"


def test_window_label_rule_and_sampling(cfg):
    df = pl.concat([rows(6, label=0, family="normal"), rows(4, t0=1_600_000_010.0, label=1, family="ddos"),
                    rows(3, host="192.168.1.11", label=1, family="ddos"),
                    rows(3, host="192.168.1.11", t0=1_600_000_020.0, label=0, family="normal"),
                    rows(2, host="8.8.8.8")])
    w, ev = build_windows(df, cfg.data)
    cat = dict(w.select("window_id", "category").iter_rows())
    assert set(cat.values()) == {"ambiguous", "attack"}
    assert cat[[k for k in cat if k.startswith("192.168.1.10|")][0]] == "ambiguous"  # 4/10 < 0.5
    assert not any(k.startswith("8.8.8.8") for k in cat)  # only local originators are hosts
    big = rows(1000, step=0.1)
    big = big.with_columns(window_id=pl.lit("w"))
    s1, s2 = sample_events(big, 256), sample_events(big.sample(fraction=1.0, shuffle=True, seed=1).sort("ts"), 256)
    assert s1.height == 256 and s1["ts"].to_list() == s2["ts"].to_list()
    assert s1["ts"][0] == big["ts"][0]  # evenly spaced from the first row


def test_cleaning_rules(cfg):
    router = rows(2, resp_h=cfg.data.router_ip, resp_p=53, label=1, family="scanning")
    mitm = rows(2, t0=1_600_000_050.0, label=1, family="mitm")
    dup = rows(1, t0=1_600_000_100.0)
    df, st = clean_labelled(pl.concat([router, mitm, dup, dup, rows(2, host="8.8.8.8")]), cfg.data)
    assert st["dropped_router_dns_attack"] == 2 and st["dropped_excluded_family"] == 2
    assert st["dropped_nonlocal_originator"] == 2 and st["dropped_duplicate"] == 1 and df.height == 1


def test_toniot_snippet_to_window_set(tmp_path, cfg):
    """Synthetic TON_IoT CSV through parse, split_rejects, cleaning, windows, content hashes, splits, cross-split
    dedup and window_set (no strings or ledger) into a validated WindowSet."""
    base = dict(zip(zeek._TON_COLUMNS, ["0", "192.168.1.10", "40000", "192.168.1.20", "80", "tcp", "-", "0.5", "100",
                                        "2000", "SF", "0", "5", "300", "6", "2300", "-", "0", "0", *["-"] * 12, "0",
                                        "0", "0", "-", "-", "0", "normal"], strict=True))

    def row(slot: int, host: str, family: str = "normal", **cols: str) -> str:
        r = {**base, "ts": str(1_554_198_000 + 300 * slot + 1), "src_ip": host, "label": str(int(family != "normal")),
             "type": family, "src_bytes": str(100 + slot + 1000 * int(host.rsplit(".", 1)[1])), **cols}
        return ",".join(r.values())

    lines = [row(s, "192.168.1.10") for s in range(40)] + [row(s, "192.168.1.37", "scanning") for s in range(40)]
    lines += [row(s, "192.168.1.38", "injection") for s in range(4)] + [row(s, "192.168.1.39", "backdoor")
                                                                        for s in range(10)]
    lines += [row(0, "192.168.1.10"),  # exact duplicate
              row(1, "192.168.1.37", "scanning", dst_ip=cfg.data.router_ip, dst_port="53"),  # gateway-DNS noise
              row(2, "8.8.8.8"),  # non-local originator
              row(3, "192.168.1.10", src_bytes="x")]  # unparseable orig_bytes
    p = tmp_path / "Network_dataset_1.csv"
    p.write_text(",".join(zeek._TON_COLUMNS) + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    df, rej = zeek.split_rejects(zeek.scan_toniot([p]).collect(), "t")
    assert rej == {"unparseable_orig_bytes": 1}
    df, st = clean_labelled(df, cfg.data)
    assert (st["dropped_duplicate"], st["dropped_router_dns_attack"], st["dropped_nonlocal_originator"]) == (1, 1, 1)
    w, ev = build_windows(df, cfg.data)
    w = assign_splits(w.join(content_hashes(w, ev, featurise(ev, cfg.data.local_networks)), on="window_id"), cfg.data)
    w, moved = drop_cross_split_duplicates(w)
    assert moved == 0 and w["content_hash"].n_unique() == w.height  # bytes differ per host and slot
    by = {g: set(d["split"]) for (g,), d in w.group_by("group")}
    assert by["normal"] == by["attack:scanning"] == {"train", "val", "report_test", "sealed_test", "embargo"}
    assert by["attack:injection"] == {"val"} and by["attack:backdoor"] == {"report_test", "sealed_test", "embargo"}
    meta = w.filter(pl.col("split").is_in(["train", "val"])).sort("window_id")
    ws = window_set(meta, ev.filter(pl.col("window_id").is_in(meta["window_id"].implode())).sort("window_id", "pos"),
                    cfg.data.local_networks, np.zeros(meta.height, dtype=np.int64))
    assert len(ws) == meta.height == len(ws.events) and ws.context.shape == (meta.height, len(CONTEXT))
    assert {e.shape for e in ws.events} == {(1, len(event_feature_names()))}


def test_sealed_split_refuses(cfg, monkeypatch):
    monkeypatch.delenv("TRILENS_UNSEAL", raising=False)
    with pytest.raises(SealedSplitError):
        load_windows(cfg, ("sealed_test",), purpose="test")


@needs_data
def test_processed_split_integrity(cfg):
    w = pl.read_parquet(cfg.paths.processed / "windows.parquet")
    assert w["window_id"].is_unique().all()
    train = w.filter(pl.col("split") == "train")
    assert set(train["group"].unique()) <= {"normal", *[f"attack:{f}" for f in cfg.data.known_families]}
    for fam in [*cfg.data.heldout_families, cfg.data.validation_family]:
        assert w.filter((pl.col("group") == f"attack:{fam}") & pl.col("split").is_in(["train", "train_unused"])).height == 0
    held = w.filter(pl.col("group") == f"normal:{cfg.data.heldout_service}")
    assert set(held["split"].unique()) <= {"report_test", "sealed_test", "embargo"}
    evals = w.filter(pl.col("split").is_in(EVAL_SPLITS))
    assert not set(evals["content_hash"]) & set(train["content_hash"])  # no identical window across splits
    for g, d in w.filter(pl.col("split").is_in(["train", *EVAL_SPLITS])).group_by("group"):
        order = d.group_by("split").agg(pl.col("slot").min().alias("lo"), pl.col("slot").max().alias("hi"))
        spans = {s: (lo, hi) for s, lo, hi in order.iter_rows()}
        seq = [spans[s] for s in ("train", "val", "report_test", "sealed_test") if s in spans]
        if g[0] != "attack:" + cfg.data.validation_family:
            assert all(a[1] < b[0] for a, b in zip(seq, seq[1:], strict=False)), g


@needs_data
def test_ledger_covers_training_and_cap(cfg):
    led = json.loads((cfg.paths.outputs / "ledger.json").read_text(encoding="utf-8"))
    assert led["total"] <= cfg.ledger.cap <= 10_000
    w = pl.read_parquet(cfg.paths.processed / "windows.parquet")
    assert set(w.filter(pl.col("split") == "train")["window_id"]) == set(led["items"]["windows"])
    s = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    assert set(s.filter(pl.col("split") == "train")["id"]) == set(led["items"]["strings"])
    assert not set(s.filter(pl.col("split") != "train")["text"]) & set(s.filter(pl.col("split") == "train")["text"])


@needs_data
def test_dga_test_families_unseen(cfg):
    s = pl.read_parquet(cfg.paths.processed / "strings.parquet").filter(pl.col("source") == "umudga")
    tr, te = set(s.filter(pl.col("split") == "train")["group"]), set(s.filter(pl.col("split") == "test")["group"])
    assert te and not tr & te


@needs_data
def test_featurised_windows_finite(cfg):
    ws = load_windows(cfg, ("val",), purpose="test")
    assert len(ws.events) == len(ws) and all(np.isfinite(e).all() for e in ws.events[:500])
    assert max(len(e) for e in ws.events) <= cfg.data.max_events
