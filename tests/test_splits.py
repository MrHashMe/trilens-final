import json
from itertools import combinations

import numpy as np
import polars as pl
import pytest
from conftest import needs_data, rows

from trilens.data import zeek
from trilens.data.dataset import SealedSplitError, load_windows, window_set
from trilens.data.ledger import canonical_window_id
from trilens.data.splits import (
    DEDUP_ORDER,
    EVAL_SPLITS,
    assign_splits,
    drop_cross_split_duplicates,
    enforce_pairwise_dedup,
    heldout_normal_hosts,
    host_family_matrix,
    verify_zero_cross_split_collisions,
)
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
    groups = [
        ("normal", None, "dns"),
        ("normal", None, "http"),
        *[
            ("attack", f, "-")
            for f in [
                *cfg.data.known_families,
                cfg.data.validation_family,
                *cfg.data.heldout_families,
                "mitm",
            ]
        ],
        ("ambiguous", "ddos", "-"),
    ]
    out = []
    for gi, (cat, fam, svc) in enumerate(groups):
        for slot in range(200):
            host = f"192.168.1.{gi}"
            out.append(
                {
                    "window_id": f"{host}|{slot}",
                    "orig_h": host,
                    "slot": slot,
                    "n_events": 10 + gi,
                    "category": cat,
                    "family": fam,
                    "dominant_service": svc,
                    "content_hash": f"h{gi}-{slot}",
                    "full_content_hash": f"fh{gi}-{slot}",
                }
            )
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
        last = {
            s: d.filter(pl.col("split") == s)["slot"] for s in ("train", "val", "report_test", "sealed_test")
        }
        assert last["train"].max() < last["val"].min() < last["val"].max() < last["report_test"].min()
        assert last["report_test"].max() < last["sealed_test"].min()  # time-ordered, never interleaved
        assert d.filter(pl.col("split") == "embargo").height == 3 * cfg.data.embargo_slots


def test_pure_normal_host_holdout_preserves_time_monotonicity(cfg):
    """~25 pure-normal hosts are held out from train time blocks while preserving strict time monotonicity."""
    recs = []
    # 55 pure-normal hosts spanning slots 0..99 + 2 dual-role hosts also appearing in attack:ddos
    for h_idx in range(57):
        host = f"192.168.10.{h_idx + 1}"
        for slot in range(100):
            recs.append(
                {
                    "window_id": f"{host}|{slot}",
                    "orig_h": host,
                    "slot": slot,
                    "n_events": 5 + (h_idx % 20) * 10,
                    "category": "normal",
                    "family": None,
                    "dominant_service": "dns",
                    "content_hash": f"n-{h_idx}-{slot}",
                    "full_content_hash": f"fn-{h_idx}-{slot}",
                }
            )
    # Dual-role attacker hosts (indices 0 and 1): MUST NEVER be selected as pure_normal_hosts
    for dual_host in ("192.168.10.1", "192.168.10.2"):
        for slot in range(100, 140):
            recs.append(
                {
                    "window_id": f"{dual_host}|{slot}",
                    "orig_h": dual_host,
                    "slot": slot,
                    "n_events": 200,
                    "category": "attack",
                    "family": "ddos",
                    "dominant_service": "-",
                    "content_hash": f"a-{dual_host}-{slot}",
                    "full_content_hash": f"fa-{dual_host}-{slot}",
                }
            )
    w = assign_splits(pl.DataFrame(recs, infer_schema_length=None), cfg.data, seed=cfg.seed)
    held = heldout_normal_hosts(w)
    assert len(held) == cfg.data.pure_normal_holdout_hosts == 25
    assert "192.168.10.1" not in held and "192.168.10.2" not in held  # dual-role hosts excluded
    train_hosts = set(
        w.filter((pl.col("group") == "normal") & (pl.col("split") == "train"))["orig_h"].to_list()
    )
    assert not (set(held) & train_hosts)  # zero heldout pure-normal hosts in train
    # Held-out hosts still appear in val/report_test/sealed_test
    for ev_split in EVAL_SPLITS:
        ev_hosts = set(
            w.filter((pl.col("group") == "normal") & (pl.col("split") == ev_split))["orig_h"].to_list()
        )
        assert set(held) <= ev_hosts
    # Strict time monotonicity preserved on normal
    norm = w.filter(pl.col("group") == "normal")
    spans = {
        s: (norm.filter(pl.col("split") == s)["slot"].min(), norm.filter(pl.col("split") == s)["slot"].max())
        for s in ("train", "val", "report_test", "sealed_test")
    }
    assert spans["train"][1] < spans["val"][0]
    assert spans["val"][1] < spans["report_test"][0]
    assert spans["report_test"][1] < spans["sealed_test"][0]

    hfm = host_family_matrix(w)
    assert set(hfm.columns) == {"orig_h", "family", "split", "windows"}
    assert hfm["windows"].sum() == w.height


def test_cross_split_duplicates_moved(cfg):
    w = assign_splits(_windows(cfg), cfg.data)
    train_hash = w.filter(pl.col("split") == "train")["content_hash"][0]
    victim = w.filter(pl.col("split") == "report_test")["window_id"][0]
    w = w.with_columns(
        content_hash=pl.when(pl.col("window_id") == victim)
        .then(pl.lit(train_hash))
        .otherwise(pl.col("content_hash"))
    )
    out, n = drop_cross_split_duplicates(w)
    assert n == 1 and out.filter(pl.col("window_id") == victim)["split"][0] == "dup_of_train"


def test_enforce_pairwise_dedup_all_15_pairs_and_both_hashes():
    """All C(6,2)=15 window split pairs have 0 collisions on BOTH content_hash and full_content_hash."""
    rows_list = []
    wid = 0
    # Unique base rows per split
    for s in DEDUP_ORDER:
        for k in range(3):
            rows_list.append(
                {
                    "window_id": f"192.168.1.1|{wid}",
                    "split": s,
                    "content_hash": f"ch-{s}-{k}",
                    "full_content_hash": f"fh-{s}-{k}",
                }
            )
            wid += 1
    # Inject one content_hash collision and one full_content_hash-only collision for EVERY earlier->later pair (15 pairs)
    for earlier, later in combinations(DEDUP_ORDER, 2):
        rows_list.append(
            {
                "window_id": f"192.168.1.2|{wid}",
                "split": later,
                "content_hash": f"ch-{earlier}-0",
                "full_content_hash": f"fh-unique-{wid}",
            }
        )
        wid += 1
        rows_list.append(
            {
                "window_id": f"192.168.1.3|{wid}",
                "split": later,
                "content_hash": f"ch-unique-{wid}",
                "full_content_hash": f"fh-{earlier}-1",
            }
        )
        wid += 1

    df = pl.DataFrame(rows_list)
    out, report = enforce_pairwise_dedup(df)
    assert report["total_moved"] == 30  # 15 pairs x 2 hashes
    assert verify_zero_cross_split_collisions(out) == {}
    matrix = report["cross_split_dup_matrix"]
    for earlier, later in combinations(DEDUP_ORDER, 2):
        assert matrix[earlier][later] == 2
        assert matrix[later][earlier] == 0
    for s in DEDUP_ORDER:
        assert report["unique_content_hash_rate"][s]["windows"] == 3
        assert report["unique_content_hash_rate"][s]["unique_content_hash_rate"] == pytest.approx(1.0)


def test_window_label_rule_and_sampling(cfg):
    df = pl.concat(
        [
            rows(6, label=0, family="normal"),
            rows(4, t0=1_600_000_010.0, label=1, family="ddos"),
            rows(3, host="192.168.1.11", label=1, family="ddos"),
            rows(3, host="192.168.1.11", t0=1_600_000_020.0, label=0, family="normal"),
            rows(2, host="8.8.8.8"),
        ]
    )
    w, ev = build_windows(df, cfg.data)
    cat = dict(w.select("window_id", "category").iter_rows())
    assert set(cat.values()) == {"ambiguous", "attack"}
    assert cat[[k for k in cat if k.startswith("192.168.1.10|")][0]] == "ambiguous"  # 4/10 < 0.5
    assert not any(k.startswith("8.8.8.8") for k in cat)  # only local originators are hosts
    big = rows(1000, step=0.1)
    big = big.with_columns(window_id=pl.lit("w"))
    s1, s2 = (
        sample_events(big, 256),
        sample_events(big.sample(fraction=1.0, shuffle=True, seed=1).sort("ts"), 256),
    )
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
    base = dict(
        zip(
            zeek._TON_COLUMNS,
            [
                "0",
                "192.168.1.10",
                "40000",
                "192.168.1.20",
                "80",
                "tcp",
                "-",
                "0.5",
                "100",
                "2000",
                "SF",
                "0",
                "5",
                "300",
                "6",
                "2300",
                "-",
                "0",
                "0",
                *["-"] * 12,
                "0",
                "0",
                "0",
                "-",
                "-",
                "0",
                "normal",
            ],
            strict=True,
        )
    )

    def row(slot: int, host: str, family: str = "normal", **cols: str) -> str:
        r = {
            **base,
            "ts": str(1_554_198_000 + 300 * slot + 1),
            "src_ip": host,
            "label": str(int(family != "normal")),
            "type": family,
            "src_bytes": str(100 + slot + 1000 * int(host.rsplit(".", 1)[1])),
            **cols,
        }
        return ",".join(r.values())

    lines = [row(s, "192.168.1.10") for s in range(40)] + [
        row(s, "192.168.1.37", "scanning") for s in range(40)
    ]
    lines += [row(s, "192.168.1.38", "injection") for s in range(4)] + [
        row(s, "192.168.1.39", "backdoor") for s in range(10)
    ]
    lines += [
        row(0, "192.168.1.10"),  # exact duplicate
        row(1, "192.168.1.37", "scanning", dst_ip=cfg.data.router_ip, dst_port="53"),  # gateway-DNS noise
        row(2, "8.8.8.8"),  # non-local originator
        row(3, "192.168.1.10", src_bytes="x"),  # unparseable orig_bytes
    ]
    p = tmp_path / "Network_dataset_1.csv"
    p.write_text(",".join(zeek._TON_COLUMNS) + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    df, rej = zeek.split_rejects(zeek.scan_toniot([p]).collect(), "t")
    assert rej == {"unparseable_orig_bytes": 1}
    df, st = clean_labelled(df, cfg.data)
    assert (st["dropped_duplicate"], st["dropped_router_dns_attack"], st["dropped_nonlocal_originator"]) == (
        1,
        1,
        1,
    )
    w, ev = build_windows(df, cfg.data)
    w = assign_splits(
        w.join(content_hashes(w, ev, featurise(ev, cfg.data.local_networks)), on="window_id"), cfg.data
    )
    w, moved = drop_cross_split_duplicates(w)
    assert moved == 0 and w["content_hash"].n_unique() == w.height  # bytes differ per host and slot
    assert verify_zero_cross_split_collisions(w) == {}
    by = {g: set(d["split"]) for (g,), d in w.group_by("group")}
    assert by["normal"] == by["attack:scanning"] == {"train", "val", "report_test", "sealed_test", "embargo"}
    assert by["attack:injection"] == {"val"} and by["attack:backdoor"] == {
        "report_test",
        "sealed_test",
        "embargo",
    }
    meta = w.filter(pl.col("split").is_in(["train", "val"])).sort("window_id")
    ws = window_set(
        meta,
        ev.filter(pl.col("window_id").is_in(meta["window_id"].implode())).sort("window_id", "pos"),
        cfg.data.local_networks,
        np.zeros(meta.height, dtype=np.int64),
    )
    assert len(ws) == meta.height == len(ws.events) and ws.context.shape == (meta.height, len(CONTEXT))
    assert {e.shape for e in ws.events} == {(1, len(event_feature_names()))}


def test_sealed_split_refuses(cfg, monkeypatch, tmp_path):
    """Pre-freeze (no sealed_receipt.json) refuses sealed_test without TRILENS_UNSEAL=final-test."""
    monkeypatch.delenv("TRILENS_UNSEAL", raising=False)
    pre_freeze = cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"outputs": tmp_path / "outputs"})}
    )
    with pytest.raises(SealedSplitError):
        load_windows(pre_freeze, ("sealed_test",), purpose="test")


@needs_data
def test_processed_split_integrity(cfg):
    w = pl.read_parquet(cfg.paths.processed / "windows.parquet")
    assert w["window_id"].is_unique().all()
    train = w.filter(pl.col("split") == "train")
    assert set(train["group"].unique()) <= {"normal", *[f"attack:{f}" for f in cfg.data.known_families]}
    for fam in [*cfg.data.heldout_families, cfg.data.validation_family]:
        assert (
            w.filter(
                (pl.col("group") == f"attack:{fam}")
                & pl.col("split").is_in(["train", "train_unused", "hand_labelled"])
            ).height
            == 0
        )
    held = w.filter(pl.col("group") == f"normal:{cfg.data.heldout_service}")
    assert set(held["split"].unique()) <= {"report_test", "sealed_test", "embargo", "dup_of_report_test"}
    # Zero collisions across ALL C(6,2)=15 window split pairs on BOTH content_hash and full_content_hash
    assert verify_zero_cross_split_collisions(w) == {}
    # Zero heldout pure-normal hosts in train
    held_hosts = set(heldout_normal_hosts(w))
    assert not (held_hosts & set(train["orig_h"].to_list()))
    # Strict time monotonicity on all split groups
    for g, d in w.filter(pl.col("split").is_in(["train", *EVAL_SPLITS])).group_by("group"):
        order = d.group_by("split").agg(pl.col("slot").min().alias("lo"), pl.col("slot").max().alias("hi"))
        spans = {s: (lo, hi) for s, lo, hi in order.iter_rows()}
        seq = [spans[s] for s in ("train", "val", "report_test", "sealed_test") if s in spans]
        if g[0] != "attack:" + cfg.data.validation_family:
            assert all(a[1] < b[0] for a, b in zip(seq, seq[1:], strict=False)), g
    # Zero collisions across ALL C(3,2)=3 strings.parquet split pairs
    s = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    for a, b in combinations(("train", "val", "test"), 2):
        ta = set(s.filter(pl.col("split") == a)["text"].to_list())
        tb = set(s.filter(pl.col("split") == b)["text"].to_list())
        assert not (ta & tb), f"strings collision {a}∩{b}"


@needs_data
def test_ledger_covers_training_and_cap(cfg):
    led = json.loads((cfg.paths.outputs / "ledger.json").read_text(encoding="utf-8"))
    assert led["total"] <= cfg.ledger.planned_supervised <= cfg.ledger.cap <= 10_000
    w = pl.read_parquet(cfg.paths.processed / "windows.parquet")
    expected_w = {
        canonical_window_id(wid) for wid in w.filter(pl.col("split") == "train")["window_id"].to_list()
    }
    assert expected_w == set(led["items"]["windows"])
    s = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    reg_s = set(led["items"].get("strings", [])) | set(led["items"].get("hard_neg_strings", []))
    assert set(s.filter(pl.col("split") == "train")["id"].to_list()) == reg_s
    for a, b in combinations(("train", "val", "test"), 2):
        assert not (
            set(s.filter(pl.col("split") == a)["text"].to_list())
            & set(s.filter(pl.col("split") == b)["text"].to_list())
        )


@needs_data
def test_dga_test_families_unseen(cfg):
    s = pl.read_parquet(cfg.paths.processed / "strings.parquet").filter(pl.col("source") == "umudga")
    tr, te = (
        set(s.filter(pl.col("split") == "train")["group"]),
        set(s.filter(pl.col("split") == "test")["group"]),
    )
    assert te and not tr & te


@needs_data
def test_featurised_windows_finite(cfg):
    ws = load_windows(cfg, ("val",), purpose="test")
    assert len(ws.events) == len(ws) and all(np.isfinite(e).all() for e in ws.events[:500])
    assert max(len(e) for e in ws.events) <= cfg.data.max_events


def test_has_dns_dropout_augmentation_preserves_tls_and_conn():
    """v1.1.0 T2-6: DNS metadata dropout zeroes DNS columns, sets none-flags, and keeps TLS/conn intact."""
    from trilens.data.dataset import augment_with_context

    names = event_feature_names()
    e = np.zeros((4, len(names)), dtype=np.float32)
    e[:, names.index("log_orig_bytes")] = 6.5
    e[:, names.index("has_dns")] = 1.0
    e[:, names.index("dns_RD")] = 1.0
    e[:, names.index("dns_RA")] = 1.0
    e[:, names.index("dns_qtype=1")] = 1.0
    e[:, names.index("dns_rcode=0")] = 1.0
    e[:, names.index("has_ssl")] = 1.0
    e[:, names.index("ssl_version=TLSv13")] = 1.0
    ctx = np.array([1.6, 0.7, 0.7, 0.7, 3.0, 2.0], dtype=np.float32)

    rng = np.random.default_rng(7)
    e_aug, ctx_aug = augment_with_context(e, ctx, rng, crop_min=1.0, dropout=0.0, has_dns_drop_prob=1.0)
    # Input array was not mutated in place
    assert float(e[0, names.index("has_dns")]) == 1.0
    # DNS flags zeroed, none one-hots set, TLS/conn intact
    assert np.all(e_aug[:, names.index("has_dns")] == 0.0)
    assert np.all(e_aug[:, names.index("dns_RD")] == 0.0)
    assert np.all(e_aug[:, names.index("dns_RA")] == 0.0)
    assert np.all(e_aug[:, names.index("dns_qtype=1")] == 0.0)
    assert np.all(e_aug[:, names.index("dns_qtype=none")] == 1.0)
    assert np.all(e_aug[:, names.index("dns_rcode=0")] == 0.0)
    assert np.all(e_aug[:, names.index("dns_rcode=none")] == 1.0)
    assert np.all(e_aug[:, names.index("has_ssl")] == 1.0)
    assert np.all(e_aug[:, names.index("ssl_version=TLSv13")] == 1.0)
    assert np.all(e_aug[:, names.index("log_orig_bytes")] == 6.5)
    # Because has_ssl == 1, log_strings stays non-zero
    assert float(ctx_aug[5]) == pytest.approx(2.0)

    # Pure DNS-only window (no HTTP/SSL) also zeroes log_strings when DNS metadata drops
    e_dns_only = e.copy()
    e_dns_only[:, names.index("has_ssl")] = 0.0
    _, ctx_dns_only = augment_with_context(
        e_dns_only, ctx, rng, crop_min=1.0, dropout=0.0, has_dns_drop_prob=1.0
    )
    assert float(ctx_dns_only[5]) == 0.0


def test_dns_row_dropout_and_raster_col1_zeroing():
    """v1.2.0 P1 fix: physically drop service=dns rows when >=5 non-DNS rows remain & zero Branch-A DNS col 1."""
    from trilens.data.dataset import (
        DNS_SERVICE_BUCKET_IDX,
        augment_raster_dns_drop,
        augment_with_context,
        has_min_non_dns_events,
    )

    names = event_feature_names()
    svc_dns = names.index("service=dns")
    svc_ssl = names.index("service=ssl")
    rel_t = names.index("rel_t")
    log_dt = names.index("log_dt")

    # 3 DNS rows + 6 SSL rows -> >=5 non-DNS rows: must drop all 3 DNS rows
    e = np.zeros((9, len(names)), dtype=np.float32)
    e[:, rel_t] = np.linspace(0.0, 0.8, 9, dtype=np.float32)
    e[:3, svc_dns] = 1.0
    e[:3, names.index("has_dns")] = 1.0
    e[3:, svc_ssl] = 1.0
    e[3:, names.index("has_ssl")] = 1.0
    ctx = np.array(
        [np.log1p(9.0), np.log1p(3.0), np.log1p(2.0), np.log1p(9.0), np.log1p(240.0), np.log1p(4.0)],
        dtype=np.float32,
    )

    assert bool(has_min_non_dns_events([e], min_non_dns_events=5)[0]) is True
    rng = np.random.default_rng(7)
    e_aug, ctx_aug, dropped = augment_with_context(
        e, ctx, rng, crop_min=1.0, dropout=0.0, has_dns_drop_prob=1.0, return_dns_dropped=True
    )
    assert dropped is True
    assert len(e_aug) == 6
    assert np.all(e_aug[:, svc_dns] == 0.0)
    assert np.all(e_aug[:, svc_ssl] == 1.0)
    assert float(e_aug[0, log_dt]) == 0.0
    assert float(ctx_aug[0]) == pytest.approx(float(np.log1p(6.0)), abs=1e-4)
    assert float(ctx_aug[1]) == pytest.approx(float(np.log1p(2.0)), abs=1e-4)
    assert float(ctx_aug[2]) == pytest.approx(float(np.log1p(1.0)), abs=1e-4)
    assert float(ctx_aug[5]) == pytest.approx(float(np.log1p(4.0)), abs=1e-4)

    # Fewer than 5 non-DNS rows (3 DNS + 2 SSL): keeps rows intact, only clears metadata flags
    e_small = e[:5].copy()
    assert bool(has_min_non_dns_events([e_small], min_non_dns_events=5)[0]) is False
    e_s_aug, _, dropped_small = augment_with_context(
        e_small, ctx, rng, crop_min=1.0, dropout=0.0, has_dns_drop_prob=1.0, return_dns_dropped=True
    )
    assert dropped_small is False
    assert len(e_s_aug) == 5

    # TrafficImageCNN Branch-A col 1 zeroing: mixed SSL+DNS drops col 1; pure-DNS stays intact
    rasters = np.zeros((2, 3, 60, 32), dtype=np.float32)
    rasters[0, :, :, DNS_SERVICE_BUCKET_IDX] = 0.5
    rasters[0, :, :, 3] = 0.8  # svc:ssl
    rasters[1, :, :, DNS_SERVICE_BUCKET_IDX] = 0.5  # pure DNS (no non-DNS service)
    r_aug, flags = augment_raster_dns_drop(rasters, rng, has_dns_drop_prob=1.0)
    assert flags.tolist() == [True, False]
    assert np.all(r_aug[0, :, :, DNS_SERVICE_BUCKET_IDX] == 0.0)
    assert np.all(r_aug[0, :, :, 3] == 0.8)
    assert np.all(r_aug[1, :, :, DNS_SERVICE_BUCKET_IDX] == 0.5)
    assert float(rasters[0, 0, 0, DNS_SERVICE_BUCKET_IDX]) == 0.5  # no in-place mutation
