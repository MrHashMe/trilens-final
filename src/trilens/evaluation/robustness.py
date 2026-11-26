"""Domain-specific robustness evaluation suite R1-R6 (Spec §7.4).

Evaluates TriLens across 6 domain-authentic network telemetry stresses x 5 severity levels:
- R1: Event Dropout {0%, 10%, 25%, 50%, 75%}
- R2: TLS 1.3 / DNS Blackout {0%, 25%, 50%, 75%, 100%}
- R3: C2 Beacon Jitter {0s, +-2s, +-5s, +-15s, +-30s} on 90s periodic beacons
- R4: Background Noise Dilution {0, 50, 200, 1000, 5000} benign events injected into attack windows (Conn vs Image)
- R5: Field Corruption {0%, 25%, 50%, 75%, 100%} of service, bytes, and conn_state
- R6: IP Renumbering & Clock Shift {0, +3h, +12h, +7d, +180d} asserting 0.0% verdict flips

v1.1.0 T1-5 fix: L0 (0% stress) uses the exact pre-subsampling ``traffic_images.npz`` rasters & series from
``report_test`` so L0 matches ``report_test`` cleanly.
v1.2.0 fix: R1 and R5 L1-L4 perturb the pre-subsampling full ``traffic_images.npz`` tensors directly
(binomial thinning of Ch0/Ch2/series for R1; proportional service/state/byte-bucket & Ch1/Ch2/bytes_s
corruption for R5) instead of rebuilding rasters from 256-capped ``events.parquet``, eliminating the
artificial L0->L1 ``image_macro_f1`` cliff completely.
"""

import csv
import ipaddress
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows, window_set
from trilens.data.schema import CANONICAL
from trilens.data.traffic_image import _LOG_DENSITY_SCALE, compute_periodicity_peak
from trilens.data.windows import CONTEXT, build_windows_with_images, featurise, window_strings
from trilens.evaluation.ablations import build_a11_beacon_benchmark
from trilens.evaluation.metrics import (
    abstention_rate,
    benign_false_escalation,
    known_macro_f1,
    unknown_to_normal_leakage,
)
from trilens.evaluation.scoring import ScoredBatch, score_window_set
from trilens.pipeline.triage import Scorer, Thresholds, load_thresholds
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json

ROBUSTNESS_COLUMNS = [
    "suite",
    "level",
    "level_label",
    "known_macro_f1",
    "unknown_to_normal_leakage",
    "benign_false_escalation",
    "abstention_rate",
    "flip_rate",
    "conn_macro_f1",
    "image_macro_f1",
    "aux_metric_name",
    "aux_metric_value",
]


def _labels_from_meta(meta: pl.DataFrame, names: list[str]) -> np.ndarray:
    return np.array(
        [
            names.index(f) if c == "attack" and f in names else (0 if c == "normal" else UNKNOWN)
            for c, f in meta.select("category", "family").iter_rows()
        ],
        dtype=np.int64,
    )


def _slice_ws_by_wids(ws: WindowSet, wids: list[str]) -> WindowSet:
    idx_map = {wid: i for i, wid in enumerate(ws.meta["window_id"].to_list())}
    sel = [idx_map[wid] for wid in wids if wid in idx_map]
    sel_arr = np.array(sel, dtype=np.int64)
    return WindowSet(
        meta=ws.meta[sel],
        events=[ws.events[i] for i in sel],
        context=ws.context[sel_arr],
        y=ws.y[sel_arr],
        rasters=ws.rasters[sel_arr] if ws.rasters is not None else None,
        series=ws.series[sel_arr] if ws.series is not None else None,
        periodicity_peak=ws.periodicity_peak[sel_arr] if ws.periodicity_peak is not None else None,
    )


def _rebuild_ws(
    df: pl.DataFrame, cfg: Config, names: list[str], y_override: np.ndarray | None = None
) -> WindowSet:
    w, ev, imgs = build_windows_with_images(df, cfg.data)
    y = y_override if y_override is not None else _labels_from_meta(w, names)
    return window_set(
        w,
        ev,
        cfg.data.local_networks,
        y,
        rasters=imgs.rasters,
        series=imgs.series,
        periodicity_peak=imgs.periodicity_peak,
    )


def _summarize(
    suite: str,
    level: float,
    level_label: str,
    ws: WindowSet,
    sb: ScoredBatch,
    base_verdicts: np.ndarray | None,
    n_cls: int,
    *,
    aux_name: str = "",
    aux_val: float = float("nan"),
) -> dict[str, object]:
    y = ws.y
    flip = (
        float((sb.verdict != base_verdicts).mean())
        if (base_verdicts is not None and len(base_verdicts) == len(sb.verdict) and len(sb.verdict) > 0)
        else 0.0
    )
    conn_f1 = float(known_macro_f1(y, sb.probs_conn, n_cls))
    img_f1 = float(known_macro_f1(y, sb.probs_img, n_cls)) if sb.probs_img is not None else float("nan")
    return {
        "suite": suite,
        "level": level,
        "level_label": level_label,
        "known_macro_f1": round(float(known_macro_f1(y, sb.probs_fused, n_cls)), 4),
        "unknown_to_normal_leakage": round(float(unknown_to_normal_leakage(y, sb.verdict)), 4),
        "benign_false_escalation": round(float(benign_false_escalation(y, sb.verdict)), 4),
        "abstention_rate": round(float(abstention_rate(sb.verdict)), 4),
        "flip_rate": round(flip, 4),
        "conn_macro_f1": round(conn_f1, 4) if np.isfinite(conn_f1) else float("nan"),
        "image_macro_f1": round(img_f1, 4) if np.isfinite(img_f1) else float("nan"),
        "aux_metric_name": aux_name,
        "aux_metric_value": round(float(aux_val), 4) if np.isfinite(aux_val) else float("nan"),
    }


def _load_split_events(cfg: Config, wids: list[str]) -> pl.DataFrame:
    return (
        pl.scan_parquet(cfg.paths.processed / "events.parquet")
        .filter(pl.col("window_id").is_in(wids))
        .select(["window_id", *CANONICAL])
        .collect()
    )


def perturb_images_r1_dropout(
    rasters: np.ndarray,
    series: np.ndarray,
    drop_prob: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perturb pre-subsampling full ``traffic_images.npz`` tensors directly under R1 event dropout ``drop_prob``.

    Uses exact binomial thinning of recovered per-cell event counts (``expm1(ch0 * _LOG_DENSITY_SCALE)``),
    splitting failed vs succeeded counts cleanly for Ch2, and proportional thinning of 1s ``count_s`` /
    ``bytes_s`` series so L0 -> L1 -> L2 -> L3 -> L4 degrades smoothly with zero 256-cap cliff.
    """
    p = float(np.clip(drop_prob, 0.0, 1.0))
    if p <= 0.0:
        r_copy = np.ascontiguousarray(rasters, dtype=np.float32).copy()
        s_copy = np.ascontiguousarray(series, dtype=np.float32).copy()
        return r_copy, s_copy, compute_periodicity_peak(s_copy)

    keep = max(0.0, 1.0 - p)
    ch0 = np.clip(rasters[:, 0].astype(np.float64), 0.0, 10.0)
    ch1 = rasters[:, 1].astype(np.float32)
    ch2 = np.clip(rasters[:, 2].astype(np.float64), 0.0, 1.0)

    n_int = np.maximum(np.rint(np.expm1(ch0 * _LOG_DENSITY_SCALE)), 0.0).astype(np.int64)
    n_fail = np.clip(np.rint(ch2 * n_int), 0, n_int).astype(np.int64)
    n_ok = n_int - n_fail
    k_fail = rng.binomial(n_fail, keep)
    k_ok = rng.binomial(n_ok, keep)
    c_new = (k_fail + k_ok).astype(np.float64)

    # Keep at least 1 event in any non-empty window so dropout matches R1's "_rk == 1" guarantee.
    orig_tot = n_int.sum(axis=(1, 2))
    new_tot = c_new.sum(axis=(1, 2))
    emptied = np.flatnonzero((orig_tot > 0) & (new_tot <= 0))
    for i in emptied:
        flat_idx = int(np.argmax(n_int[i]))
        t_i, b_i = divmod(flat_idx, n_int.shape[2])
        c_new[i, t_i, b_i] = 1.0
        if ch2[i, t_i, b_i] >= 0.5:
            k_fail[i, t_i, b_i] = 1

    ch0_new = (np.log1p(c_new) / _LOG_DENSITY_SCALE).astype(np.float32)
    ch1_new = np.where(c_new > 0.0, ch1, 0.0).astype(np.float32)
    ch2_new = np.where(c_new > 0.0, k_fail / np.maximum(c_new, 1.0), 0.0).astype(np.float32)
    r_new = np.ascontiguousarray(np.stack([ch0_new, ch1_new, ch2_new], axis=1), dtype=np.float32)

    sec_cnt = np.maximum(np.rint(np.expm1(np.clip(series[:, 0].astype(np.float64), 0.0, 20.0))), 0.0).astype(
        np.int64
    )
    sec_cnt_new = rng.binomial(sec_cnt, keep).astype(np.float64)
    sec_orig_tot = sec_cnt.sum(axis=1)
    sec_new_tot = sec_cnt_new.sum(axis=1)
    for i in np.flatnonzero((sec_orig_tot > 0) & (sec_new_tot <= 0)):
        sec_cnt_new[i, int(np.argmax(sec_cnt[i]))] = 1.0
    sec_frac = np.where(sec_cnt > 0, sec_cnt_new / np.maximum(sec_cnt, 1), 0.0)
    sec_bytes_new = np.expm1(np.clip(series[:, 1].astype(np.float64), 0.0, 30.0)) * sec_frac
    s_new = np.ascontiguousarray(
        np.stack([np.log1p(sec_cnt_new), np.log1p(np.maximum(sec_bytes_new, 0.0))], axis=1),
        dtype=np.float32,
    )
    peaks_new = compute_periodicity_peak(s_new)
    return r_new, s_new, peaks_new


def perturb_images_r5_corruption(
    rasters: np.ndarray,
    series: np.ndarray,
    corrupt_prob: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Perturb pre-subsampling full ``traffic_images.npz`` tensors directly under R5 field corruption ``corrupt_prob``.

    Corrupting ``service -> None``, ``orig/resp_bytes -> None``, and ``conn_state -> "OTH"`` on fraction ``p``
    moves fraction ``p`` of service buckets ``1..13 -> 0 (svc:none)``, state buckets ``20..24 -> 25 (OTH)``,
    and byte buckets ``27..31 -> 26 (0B)``; attenuates Ch1 byte asymmetry & ``bytes_s`` by ``(1 - p)``; and
    shifts Ch2 failure rates cleanly toward ``1.0`` on affected buckets while leaving proto/port densities intact.
    """
    p = float(np.clip(corrupt_prob, 0.0, 1.0))
    if p <= 0.0:
        return (
            np.ascontiguousarray(rasters, dtype=np.float32).copy(),
            np.ascontiguousarray(series, dtype=np.float32).copy(),
        )

    keep = max(0.0, 1.0 - p)
    ch0 = np.clip(rasters[:, 0].astype(np.float64), 0.0, 10.0)
    ch1 = rasters[:, 1].astype(np.float64)
    ch2 = np.clip(rasters[:, 2].astype(np.float64), 0.0, 1.0)

    c = np.maximum(np.expm1(ch0 * _LOG_DENSITY_SCALE), 0.0)
    c_new = c.copy()

    # Service buckets 1..13 -> bucket 0 (svc:none)
    moved_svc = c[:, :, 1:14] * p
    c_new[:, :, 1:14] = c[:, :, 1:14] * keep
    c_new[:, :, 0] = c[:, :, 0] + moved_svc.sum(axis=-1)

    # State buckets 20..24 -> bucket 25 (state:OTH_none)
    moved_st = c[:, :, 20:25] * p
    c_new[:, :, 20:25] = c[:, :, 20:25] * keep
    c_new[:, :, 25] = c[:, :, 25] + moved_st.sum(axis=-1)

    # Byte buckets 27..31 -> bucket 26 (bytes:0B)
    moved_by = c[:, :, 27:32] * p
    c_new[:, :, 27:32] = c[:, :, 27:32] * keep
    c_new[:, :, 26] = c[:, :, 26] + moved_by.sum(axis=-1)

    ch0_new = (np.log1p(c_new) / _LOG_DENSITY_SCALE).astype(np.float32)

    # Ch1 byte asymmetry shrinks toward 0 as corrupted flows lose orig/resp_bytes; bucket 26 (bytes:0B) is 0
    ch1_new = np.where(c_new > 1e-6, ch1 * keep, 0.0)
    ch1_new[:, :, 26] = 0.0

    # Ch2 outcome failure: corrupted rows get conn_state="OTH" (fail=1.0)
    ch2_new = np.where(c_new > 1e-6, ch2, 0.0)
    ch2_new[:, :, 14:20] = np.where(c_new[:, :, 14:20] > 1e-6, ch2[:, :, 14:20] * keep + p, 0.0)
    for sink_idx, moved_arr in ((0, moved_svc), (25, moved_st), (26, moved_by)):
        moved_sum = moved_arr.sum(axis=-1)
        ch2_new[:, :, sink_idx] = np.where(
            c_new[:, :, sink_idx] > 1e-6,
            (c[:, :, sink_idx] * ch2[:, :, sink_idx] + moved_sum) / np.maximum(c_new[:, :, sink_idx], 1e-9),
            0.0,
        )

    r_new = np.ascontiguousarray(
        np.stack(
            [ch0_new, ch1_new.astype(np.float32), np.clip(ch2_new, 0.0, 1.0).astype(np.float32)], axis=1
        ),
        dtype=np.float32,
    )
    s_new = np.ascontiguousarray(series, dtype=np.float32).copy()
    sec_bytes_new = np.expm1(np.clip(series[:, 1].astype(np.float64), 0.0, 30.0)) * keep
    s_new[:, 1, :] = np.log1p(np.maximum(sec_bytes_new, 0.0)).astype(np.float32)
    return r_new, s_new


def _events_aligned_to_te(ev_df: pl.DataFrame, te: WindowSet, cfg: Config) -> list[np.ndarray]:
    """Featurise perturbed ``ev_df`` (with ``window_id``) into per-window arrays aligned to ``te.meta``."""
    order_cols = [c for c in ("ts", "resp_h", "resp_p", "orig_p") if c in ev_df.columns]
    ev_sorted = ev_df.sort(["window_id", *order_cols], nulls_last=True)
    if "dt" not in ev_sorted.columns:
        ev_sorted = ev_sorted.with_columns(
            dt=pl.col("ts").diff().over("window_id").fill_null(0.0).clip(lower_bound=0.0),
        )
    if "new_resp" not in ev_sorted.columns:
        ev_sorted = ev_sorted.with_columns(new_resp=pl.col("resp_h").is_first_distinct().over("window_id"))
    feats = featurise(ev_sorted, cfg.data.local_networks, window_seconds=cfg.data.window_seconds)
    grp = ev_sorted.group_by("window_id", maintain_order=True).len()
    wids_grp = grp["window_id"].to_list()
    lens = grp["len"].to_list()
    bounds = np.cumsum([0, *lens])
    by_wid = {wid: feats[a:b] for wid, a, b in zip(wids_grp, bounds[:-1], bounds[1:], strict=True)}
    return [by_wid.get(wid, te.events[i]) for i, wid in enumerate(te.meta["window_id"].to_list())]


def _raw_context_stats_by_wid(ev_df: pl.DataFrame, te: WindowSet, cfg: Config) -> np.ndarray:
    """Compute linear-scale 6-column context stats aligned to ``te.meta['window_id']``."""
    wids = te.meta["window_id"].to_list()
    n = len(wids)
    out = np.zeros((n, len(CONTEXT)), dtype=np.float64)
    if ev_df.height == 0 or n == 0:
        return out
    agg = ev_df.group_by("window_id").agg(
        n_events=pl.len().cast(pl.Float64),
        distinct_resp_h=pl.col("resp_h").n_unique().cast(pl.Float64),
        distinct_resp_p=pl.col("resp_p").n_unique().cast(pl.Float64),
        distinct_orig_p=pl.col("orig_p").n_unique().cast(pl.Float64),
        span_s=(pl.col("ts").max() - pl.col("ts").min()).clip(lower_bound=0.0).cast(pl.Float64),
    )
    strs = window_strings(ev_df, cfg.data.max_strings_per_window).select("window_id", "n_strings")
    joined = agg.join(strs, on="window_id", how="left").with_columns(
        pl.col("n_strings").fill_null(0).cast(pl.Float64)
    )
    by_wid = {
        str(r["window_id"]): (
            float(r["n_events"]),
            float(r["distinct_resp_h"]),
            float(r["distinct_resp_p"]),
            float(r["distinct_orig_p"]),
            float(r["span_s"]),
            float(r["n_strings"]),
        )
        for r in joined.iter_rows(named=True)
    }
    for i, wid in enumerate(wids):
        vals = by_wid.get(str(wid))
        if vals is not None:
            out[i] = vals
    return out


def _recompute_context_from_perturbed_events(
    pert_ev: pl.DataFrame,
    base_ev: pl.DataFrame,
    te: WindowSet,
    cfg: Config,
) -> np.ndarray:
    """Recompute all 6 ``CONTEXT`` columns from perturbed events with zero L0->L1 subsampling cliff."""
    base_stats = _raw_context_stats_by_wid(base_ev, te, cfg)
    pert_stats = _raw_context_stats_by_wid(pert_ev, te, cfg)
    orig_lin = np.expm1(np.maximum(np.asarray(te.context, dtype=np.float64), 0.0))
    ratio = np.where(base_stats > 1e-9, pert_stats / np.maximum(base_stats, 1e-9), 0.0)
    new_lin = np.where(base_stats > 1e-9, orig_lin * ratio, pert_stats)
    # Preserve at least 1 event for non-empty windows
    new_lin[:, 0] = np.maximum(new_lin[:, 0], np.where(pert_stats[:, 0] > 0.0, 1.0, 0.0))
    return np.log1p(np.maximum(new_lin, 0.0)).astype(np.float32)


def _r1_event_dropout(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    te: WindowSet,
    base_ev: pl.DataFrame,
    names: list[str],
    seed: int,
) -> list[dict[str, object]]:
    """R1: Drop p% of events per window, recomputing all 6 CONTEXT columns & perturbing full pre-cap rasters/series."""
    levels = [0.0, 0.10, 0.25, 0.50, 0.75]
    n_cls = len(names)
    rows: list[dict[str, object]] = []
    base_v: np.ndarray | None = None
    rng = np.random.default_rng(seed + 101)
    img_rng = np.random.default_rng(seed + 1101)

    u = rng.random(base_ev.height)
    work = base_ev.with_columns(
        pl.Series("_u", u),
        pl.col("ts").cum_count().over("window_id").alias("_rk"),
    )
    for p in levels:
        if p == 0.0:
            ws_p = te
        else:
            sub = work.filter((pl.col("_rk") == 1) | (pl.col("_u") >= p)).drop("_u", "_rk")
            ev_list = _events_aligned_to_te(sub, te, cfg)
            ctx_p = _recompute_context_from_perturbed_events(sub, base_ev, te, cfg)
            if te.rasters is not None and te.series is not None:
                r_p, s_p, pk_p = perturb_images_r1_dropout(te.rasters, te.series, p, img_rng)
            else:
                r_p, s_p, pk_p = None, None, te.periodicity_peak
            ws_p = WindowSet(
                meta=te.meta,
                events=ev_list,
                context=ctx_p,
                y=te.y,
                rasters=r_p,
                series=s_p,
                periodicity_peak=pk_p,
            )
        sb_p = score_window_set(scorer, ws_p, th, cfg)
        if base_v is None:
            base_v = sb_p.verdict
        rows.append(_summarize("R1_event_dropout", p, f"{int(p * 100)}%", ws_p, sb_p, base_v, n_cls))
    return rows


def _r2_string_blackout(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    te: WindowSet,
    names: list[str],
    seed: int,
) -> list[dict[str, object]]:
    """R2: Mask p% of strings (simulating TLS 1.3 ECH / DoH blackout)."""
    levels = [0.0, 0.25, 0.50, 0.75, 1.0]
    n_cls = len(names)
    rng = np.random.default_rng(seed + 202)
    orig_strings = [list(x or []) for x in te.meta["strings"].to_list()]
    rows: list[dict[str, object]] = []
    base_v: np.ndarray | None = None

    for p in levels:
        if p == 0.0:
            masked = orig_strings
        elif p >= 1.0:
            masked = [[] for _ in orig_strings]
        else:
            masked = [[s for s in ss if rng.random() >= p] for ss in orig_strings]
        meta_m = te.meta.with_columns(
            pl.Series("strings", masked, dtype=pl.List(pl.String)),
            pl.Series("n_strings", [len(ss) for ss in masked], dtype=pl.UInt32),
        )
        ws_p = WindowSet(
            meta=meta_m,
            events=te.events,
            context=te.context,
            y=te.y,
            rasters=te.rasters,
            series=te.series,
            periodicity_peak=te.periodicity_peak,
        )
        sb_p = score_window_set(scorer, ws_p, th, cfg, use_text=(p < 1.0))
        if base_v is None:
            base_v = sb_p.verdict
        non_empty_rate = float(np.mean([len(ss) > 0 for ss in masked]))
        rows.append(
            _summarize(
                "R2_string_blackout",
                p,
                f"{int(p * 100)}%",
                ws_p,
                sb_p,
                base_v,
                n_cls,
                aux_name="windows_with_strings_rate",
                aux_val=non_empty_rate,
            )
        )
    return rows


def _r3_beacon_jitter(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    va: WindowSet,
    names: list[str],
    seed: int,
) -> list[dict[str, object]]:
    """R3: C2 Beacon Jitter {0s, +-2s, +-5s, +-15s, +-30s} on 90s periodic TLS 1.3 beacons (text masked)."""
    jitters = [0.0, 2.0, 5.0, 15.0, 30.0]
    n_cls = len(names)
    rows: list[dict[str, object]] = []
    base_v: np.ndarray | None = None
    for j in jitters:
        ws_j = build_a11_beacon_benchmark(cfg, va, n_windows=50, jitter_s=j, seed=seed + 303)
        sb_j = score_window_set(scorer, ws_j, th, cfg, use_text=False)
        if base_v is None:
            base_v = sb_j.verdict
        peak_mean = float(np.mean(ws_j.periodicity_peak)) if ws_j.periodicity_peak is not None else 0.0
        rows.append(
            _summarize(
                "R3_beacon_jitter",
                j,
                f"+-{int(j)}s" if j > 0 else "0s",
                ws_j,
                sb_j,
                base_v,
                n_cls,
                aux_name="mean_periodicity_peak",
                aux_val=peak_mean,
            )
        )
    return rows


def _r4_background_noise(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    te: WindowSet,
    va: WindowSet,
    base_ev: pl.DataFrame,
    names: list[str],
    seed: int,
) -> list[dict[str, object]]:
    """R4: Inject {0, 50, 200, 1000, 5000} benign background events into attack windows (L0 uses exact full rasters)."""
    counts = [0, 50, 200, 1000, 5000]
    n_cls = len(names)
    rng = np.random.default_rng(seed + 404)

    atk_meta = te.meta.filter(pl.col("category") == "attack").sort("window_id")
    ben_meta = te.meta.filter(pl.col("category") == "normal").sort("window_id")
    n_atk = min(150, atk_meta.height)
    n_ben = min(100, ben_meta.height)
    atk_pick = atk_meta[np.linspace(0, atk_meta.height - 1, n_atk, dtype=int).tolist()] if n_atk else atk_meta
    ben_pick = ben_meta[np.linspace(0, ben_meta.height - 1, n_ben, dtype=int).tolist()] if n_ben else ben_meta
    sub_meta = pl.concat([atk_pick, ben_pick]).sort("window_id")
    sub_wids = sub_meta["window_id"].to_list()
    ws_l0 = _slice_ws_by_wids(te, sub_wids)
    sub_ev = base_ev.filter(pl.col("window_id").is_in(sub_wids)).drop("window_id")

    y_true_map = {
        wid: (names.index(fam) if cat == "attack" and fam in names else (0 if cat == "normal" else UNKNOWN))
        for wid, cat, fam in sub_meta.select("window_id", "category", "family").iter_rows()
    }

    va_ben_wids = va.meta.filter(pl.col("category") == "normal")["window_id"].to_list()[:200]
    ben_pool = (
        pl.scan_parquet(cfg.paths.processed / "events.parquet")
        .filter(pl.col("window_id").is_in(va_ben_wids))
        .select([c for c in CANONICAL])
        .limit(10_000)
        .collect()
    )
    if ben_pool.height == 0:
        return []

    atk_hosts_slots = [
        (str(r["orig_h"]), int(r["slot"])) for r in atk_pick.select("orig_h", "slot").iter_rows(named=True)
    ]
    w_sec = cfg.data.window_seconds
    rows: list[dict[str, object]] = []
    base_v: np.ndarray | None = None

    for n_bg in counts:
        if n_bg == 0 or not atk_hosts_slots:
            ws_l = ws_l0
            y_l = ws_l0.y
        else:
            total_inj = n_bg * len(atk_hosts_slots)
            pool_idx = rng.integers(0, ben_pool.height, size=total_inj)
            sampled = ben_pool[pool_idx.tolist()]
            orig_hs = np.repeat([h for h, _ in atk_hosts_slots], n_bg)
            slots = np.repeat([s for _, s in atk_hosts_slots], n_bg)
            offsets = rng.uniform(0.1, float(w_sec) - 0.1, size=total_inj)
            ts_new = slots.astype(np.float64) * float(w_sec) + offsets
            uids = [f"r4_{n_bg}_{i}" for i in range(total_inj)]
            inj = sampled.with_columns(
                pl.Series("orig_h", orig_hs.tolist(), dtype=pl.String),
                pl.Series("ts", ts_new, dtype=pl.Float64),
                pl.Series("uid", uids, dtype=pl.String),
                pl.lit(0, dtype=pl.Int8).alias("label"),
                pl.lit(None, dtype=pl.String).alias("family"),
            )
            df_lvl = pl.concat([sub_ev, inj], how="vertical")
            w_l, ev_l, imgs_l = build_windows_with_images(df_lvl, cfg.data)
            y_l = np.array([y_true_map.get(wid, 0) for wid in w_l["window_id"].to_list()], dtype=np.int64)
            ws_l = window_set(
                w_l,
                ev_l,
                cfg.data.local_networks,
                y_l,
                rasters=imgs_l.rasters,
                series=imgs_l.series,
                periodicity_peak=imgs_l.periodicity_peak,
            )
        sb_l = score_window_set(scorer, ws_l, th, cfg)
        if base_v is None:
            base_v = sb_l.verdict
        img_f1 = (
            float(known_macro_f1(y_l, sb_l.probs_img, n_cls)) if sb_l.probs_img is not None else float("nan")
        )
        conn_f1 = float(known_macro_f1(y_l, sb_l.probs_conn, n_cls))
        rows.append(
            _summarize(
                "R4_background_noise",
                float(n_bg),
                f"+{n_bg} bg",
                ws_l,
                sb_l,
                base_v,
                n_cls,
                aux_name="image_minus_conn_f1",
                aux_val=img_f1 - conn_f1 if np.isfinite(img_f1) else float("nan"),
            )
        )
    return rows


def _r5_field_corruption(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    te: WindowSet,
    base_ev: pl.DataFrame,
    names: list[str],
    seed: int,
) -> list[dict[str, object]]:
    """R5: Corrupt p% of service, orig_bytes/resp_bytes, and conn_state fields on full pre-subsampling tensors."""
    levels = [0.0, 0.25, 0.50, 0.75, 1.0]
    n_cls = len(names)
    rng = np.random.default_rng(seed + 505)
    u = rng.random(base_ev.height)
    rows: list[dict[str, object]] = []
    base_v: np.ndarray | None = None

    for p in levels:
        if p == 0.0:
            ws_p = te
        else:
            mask = pl.Series("_m", u < p)
            corrupted = base_ev.with_columns(
                pl.when(mask)
                .then(pl.lit(None, dtype=pl.String))
                .otherwise(pl.col("service"))
                .alias("service"),
                pl.when(mask)
                .then(pl.lit(None, dtype=pl.Int64))
                .otherwise(pl.col("orig_bytes"))
                .alias("orig_bytes"),
                pl.when(mask)
                .then(pl.lit(None, dtype=pl.Int64))
                .otherwise(pl.col("resp_bytes"))
                .alias("resp_bytes"),
                pl.when(mask)
                .then(pl.lit("OTH", dtype=pl.String))
                .otherwise(pl.col("conn_state"))
                .alias("conn_state"),
            )
            ev_list = _events_aligned_to_te(corrupted, te, cfg)
            ctx_p = _recompute_context_from_perturbed_events(corrupted, base_ev, te, cfg)
            if te.rasters is not None and te.series is not None:
                r_p, s_p = perturb_images_r5_corruption(te.rasters, te.series, p)
            else:
                r_p, s_p = None, None
            ws_p = WindowSet(
                meta=te.meta,
                events=ev_list,
                context=ctx_p,
                y=te.y,
                rasters=r_p,
                series=s_p,
                periodicity_peak=te.periodicity_peak,
            )
        sb_p = score_window_set(scorer, ws_p, th, cfg)
        if base_v is None:
            base_v = sb_p.verdict
        rows.append(_summarize("R5_field_corruption", p, f"{int(p * 100)}%", ws_p, sb_p, base_v, n_cls))
    return rows


def _is_local_ip(ip: str, nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network]) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(addr in net for net in nets)


def _build_order_preserving_ip_map(ips: list[str], local_nets: list[str]) -> dict[str, str]:
    """Map unique IPs bijectively to fresh renumbered IPs preserving private/public status and lexical order.

    Uses fixed 3-digit octets ``100..250`` (base 151) so every generated IPv4 string is strictly valid,
    guaranteed collision-free (>2.2M public / >3.4M private capacity), and preserves both numerical and
    ASCII lexical ordering (critical because ``windows.ORDER`` tie-breaks equal timestamps lexically by
    ``resp_h``).
    """
    parsed_nets = [ipaddress.ip_network(n, strict=False) for n in local_nets]
    uniq = sorted({ip for ip in ips if ip is not None})
    base = 151  # octets 100..250 (fixed 3 digits -> lexical == numerical order)
    priv_i = 0
    pub_i = 0
    mapping: dict[str, str] = {}
    for ip in uniq:
        if _is_local_ip(ip, parsed_nets):
            q, d_off = divmod(priv_i, base)
            b_off, c_off = divmod(q, base)
            if b_off >= base:
                raise ValueError(f"private IP renumbering capacity exceeded ({priv_i})")
            mapping[ip] = f"10.{100 + b_off}.{100 + c_off}.{100 + d_off}"
            priv_i += 1
        else:
            q, d_off = divmod(pub_i, base)
            b_off, c_off = divmod(q, base)
            if b_off >= 100:
                raise ValueError(f"public IP renumbering capacity exceeded ({pub_i})")
            # 198.100.100.100 .. 198.199.250.250: public IPv4 outside RFC1918, 198.18.0.0/15 & 198.51.100.0/24
            mapping[ip] = f"198.{100 + b_off}.{100 + c_off}.{100 + d_off}"
            pub_i += 1
    return mapping


def _r6_ip_and_clock_shift(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    te: WindowSet,
    base_ev: pl.DataFrame,
    names: list[str],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """R6: IP renumbering + aligned clock shift {0s..+180d} (0.0% flips) plus non-aligned +150s boundary diagnostic."""
    shifts: list[tuple[int, str]] = [
        (0, "0s"),
        (3 * 3600, "+3h"),
        (12 * 3600, "+12h"),
        (7 * 86400, "+7d"),
        (180 * 86400, "+180d"),
    ]
    n_cls = len(names)
    w_sec = cfg.data.window_seconds
    ev_full = base_ev
    if (
        not {"dt", "new_resp", "pos"}.issubset(ev_full.columns)
        and (cfg.paths.processed / "events.parquet").is_file()
    ):
        wids_te = te.meta["window_id"].to_list()
        schema_cols = pl.scan_parquet(cfg.paths.processed / "events.parquet").collect_schema().names()
        keep_cols = [c for c in ("window_id", "pos", "dt", "new_resp", *CANONICAL) if c in schema_cols]
        ev_full = (
            pl.scan_parquet(cfg.paths.processed / "events.parquet")
            .filter(pl.col("window_id").is_in(wids_te))
            .select(keep_cols)
            .collect()
        )
    drop_pre = [c for c in ("window_id", "slot", "dt", "rel_t", "new_resp", "pos") if c in ev_full.columns]
    raw = ev_full.drop(drop_pre)
    orig_map = _build_order_preserving_ip_map(raw["orig_h"].to_list(), cfg.data.local_networks)
    resp_map = _build_order_preserving_ip_map(raw["resp_h"].to_list(), cfg.data.local_networks)

    # Reference build on subsampled events.parquet verifies end-to-end build_windows_with_images invariance
    # AND gives an apples-to-apples 0s baseline for the non-aligned +150s boundary-crossing diagnostic.
    w_ref, ev_ref, imgs_ref = build_windows_with_images(raw, cfg.data)
    ref_map = {
        (str(orig_map[o]), int(s)): i for i, (o, s) in enumerate(w_ref.select("orig_h", "slot").iter_rows())
    }
    te_idx_by_key = {
        (str(orig_map[o]), int(s)): i for i, (o, s) in enumerate(te.meta.select("orig_h", "slot").iter_rows())
    }

    # Exact 0s aligned baseline = full `te` (preserving pre-subsampling dt, new_resp, strings, rasters, context)
    sb_te_0 = score_window_set(scorer, te, th, cfg)
    base_by_key: dict[tuple[str, int], str] = {
        (str(orig_map[o]), int(s)): str(v)
        for o, s, v in zip(
            te.meta["orig_h"].to_list(),
            te.meta["slot"].to_list(),
            sb_te_0.verdict.tolist(),
            strict=True,
        )
    }

    rows: list[dict[str, object]] = []
    for delta_s, label in shifts:
        slot_delta = delta_s // w_sec
        if delta_s == 0:
            ws_s = te
            sb_s = sb_te_0
            flip = 0.0
            base_arr = sb_te_0.verdict
        else:
            df_s = raw.with_columns(
                pl.col("orig_h").replace_strict(orig_map, return_dtype=pl.String).alias("orig_h"),
                pl.col("resp_h").replace_strict(resp_map, return_dtype=pl.String).alias("resp_h"),
                (pl.col("ts") + float(delta_s)).alias("ts"),
            )
            w_s, ev_s, imgs_s = build_windows_with_images(df_s, cfg.data)
            ref_ord = np.array(
                [ref_map[(str(o), int(s) - slot_delta)] for o, s in w_s.select("orig_h", "slot").iter_rows()],
                dtype=np.int64,
            )
            ctx_ref = w_ref.select(list(CONTEXT)).to_numpy().astype(np.float64)[ref_ord]
            ctx_s = w_s.select(list(CONTEXT)).to_numpy().astype(np.float64)
            img_inv_ok = bool(
                np.allclose(imgs_s.rasters, imgs_ref.rasters[ref_ord], atol=1e-6)
                and np.allclose(imgs_s.series, imgs_ref.series[ref_ord], atol=1e-6)
                and np.allclose(imgs_s.periodicity_peak, imgs_ref.periodicity_peak[ref_ord], atol=1e-6)
                and np.allclose(ctx_s, ctx_ref, atol=1e-6)
            )
            if img_inv_ok and te.rasters is not None and te.series is not None:
                # Re-featurise shifted + IP-renumbered events directly (recomputing slot, rel_t, resp_private)
                # while retaining pre-subsampling dt/new_resp/strings/rasters verified invariant above.
                te_ord = np.array(
                    [
                        te_idx_by_key[(str(o), int(s) - slot_delta)]
                        for o, s in w_s.select("orig_h", "slot").iter_rows()
                    ],
                    dtype=np.int64,
                )
                ev_shifted = ev_full.with_columns(
                    pl.col("orig_h").replace_strict(orig_map, return_dtype=pl.String).alias("orig_h"),
                    pl.col("resp_h").replace_strict(resp_map, return_dtype=pl.String).alias("resp_h"),
                    (pl.col("ts") + float(delta_s)).alias("ts"),
                )
                ev_shifted = ev_shifted.with_columns(
                    slot=(pl.col("ts") // w_sec).cast(pl.Int64),
                ).with_columns(
                    window_id=pl.col("orig_h") + "|" + pl.col("slot").cast(pl.String),
                    rel_t=((pl.col("ts") - (pl.col("slot") * w_sec).cast(pl.Float64)) / float(w_sec)).clip(
                        0.0, 1.0
                    ),
                )
                if "pos" in ev_shifted.columns:
                    ev_shifted = ev_shifted.sort("window_id", "pos")
                else:
                    ev_shifted = ev_shifted.sort("window_id", "ts")
                if "dt" not in ev_shifted.columns:
                    ev_shifted = ev_shifted.with_columns(
                        dt=pl.col("ts").diff().over("window_id").fill_null(0.0).clip(lower_bound=0.0)
                    )
                if "new_resp" not in ev_shifted.columns:
                    ev_shifted = ev_shifted.with_columns(
                        new_resp=pl.col("resp_h").is_first_distinct().over("window_id")
                    )
                feats_s = featurise(ev_shifted, cfg.data.local_networks, window_seconds=w_sec)
                grp_s = ev_shifted.group_by("window_id", maintain_order=True).len()
                wids_grp = grp_s["window_id"].to_list()
                lens_s = grp_s["len"].to_list()
                bounds_s = np.cumsum([0, *lens_s])
                by_wid_s = {
                    wid: feats_s[a:b] for wid, a, b in zip(wids_grp, bounds_s[:-1], bounds_s[1:], strict=True)
                }

                meta_s = (
                    te.meta[te_ord.tolist()]
                    .with_columns(
                        pl.col("orig_h").replace_strict(orig_map, return_dtype=pl.String).alias("orig_h"),
                        (pl.col("slot") + slot_delta).alias("slot"),
                    )
                    .with_columns(
                        window_id=pl.col("orig_h") + "|" + pl.col("slot").cast(pl.String),
                        hour=((pl.col("slot") * w_sec // 3600) % 24).cast(pl.Int32),
                    )
                )
                ev_list_s = [by_wid_s[wid] for wid in meta_s["window_id"].to_list()]
                use_r = np.ascontiguousarray(te.rasters[te_ord], dtype=np.float32)
                use_s = np.ascontiguousarray(te.series[te_ord], dtype=np.float32)
                use_p = (
                    np.ascontiguousarray(te.periodicity_peak[te_ord], dtype=np.float32)
                    if te.periodicity_peak is not None
                    else imgs_s.periodicity_peak
                )
                use_y = te.y[te_ord]
                ws_s = WindowSet(
                    meta=meta_s,
                    events=ev_list_s,
                    context=np.ascontiguousarray(te.context[te_ord], dtype=np.float32),
                    y=use_y,
                    rasters=use_r,
                    series=use_s,
                    periodicity_peak=use_p,
                )
            else:
                ws_s = window_set(
                    w_s,
                    ev_s,
                    cfg.data.local_networks,
                    _labels_from_meta(w_s, names),
                    rasters=imgs_s.rasters,
                    series=imgs_s.series,
                    periodicity_peak=imgs_s.periodicity_peak,
                )
            sb_s = score_window_set(scorer, ws_s, th, cfg)
            aligned_base = np.array(
                [
                    base_by_key[(str(o), int(s) - slot_delta)]
                    for o, s in ws_s.meta.select("orig_h", "slot").iter_rows()
                ],
                dtype=object,
            )
            base_arr = aligned_base
            flip = float((sb_s.verdict != aligned_base).mean())
        rows.append(
            _summarize(
                "R6_ip_clock_shift",
                float(delta_s),
                label,
                ws_s,
                sb_s,
                base_arr,
                n_cls,
                aux_name="max_flip_rate_invariant",
                aux_val=flip,
            )
        )

    # Non-aligned +150s (half-window) boundary-crossing diagnostic: shifts events across 5-min slot boundaries.
    half_shift_s = max(1, w_sec // 2)
    ws_sub_0 = window_set(
        w_ref,
        ev_ref,
        cfg.data.local_networks,
        _labels_from_meta(w_ref, names),
        rasters=imgs_ref.rasters,
        series=imgs_ref.series,
        periodicity_peak=imgs_ref.periodicity_peak,
    )
    sb_sub_0 = score_window_set(scorer, ws_sub_0, th, cfg)
    df_150 = raw.with_columns(
        pl.col("orig_h").replace_strict(orig_map, return_dtype=pl.String).alias("orig_h"),
        pl.col("resp_h").replace_strict(resp_map, return_dtype=pl.String).alias("resp_h"),
        (pl.col("ts") + float(half_shift_s)).alias("ts"),
    )
    w_150, ev_150, imgs_150 = build_windows_with_images(df_150, cfg.data)
    ws_150 = window_set(
        w_150,
        ev_150,
        cfg.data.local_networks,
        _labels_from_meta(w_150, names),
        rasters=imgs_150.rasters,
        series=imgs_150.series,
        periodicity_peak=imgs_150.periodicity_peak,
    )
    sb_150 = score_window_set(scorer, ws_150, th, cfg)
    f1_0_sub = float(known_macro_f1(ws_sub_0.y, sb_sub_0.probs_fused, n_cls))
    f1_150 = float(known_macro_f1(ws_150.y, sb_150.probs_fused, n_cls))
    fpr_0_sub = float(benign_false_escalation(ws_sub_0.y, sb_sub_0.verdict))
    fpr_150 = float(benign_false_escalation(ws_150.y, sb_150.verdict))
    lk_0_sub = float(unknown_to_normal_leakage(ws_sub_0.y, sb_sub_0.verdict))
    lk_150 = float(unknown_to_normal_leakage(ws_150.y, sb_150.verdict))
    boundary_diag: dict[str, object] = {
        "shift_seconds": half_shift_s,
        "label": f"+{half_shift_s}s_boundary_crossing",
        "substrate": "events.parquet (apples-to-apples 0s vs +150s boundary shift)",
        "aligned_0s_full_windows": int(len(te)),
        "aligned_0s_full_known_macro_f1": round(float(known_macro_f1(te.y, sb_te_0.probs_fused, n_cls)), 4),
        "aligned_0s_subsampled_windows": int(len(ws_sub_0)),
        "aligned_0s_subsampled_known_macro_f1": round(f1_0_sub, 4),
        "aligned_0s_subsampled_benign_fpr": round(fpr_0_sub, 4),
        "aligned_0s_subsampled_unknown_leakage": round(lk_0_sub, 4),
        "shifted_150s_windows": int(len(ws_150)),
        "shifted_150s_known_macro_f1": round(f1_150, 4),
        "shifted_150s_benign_fpr": round(fpr_150, 4),
        "shifted_150s_unknown_leakage": round(lk_150, 4),
        "shifted_150s_abstention_rate": round(float(abstention_rate(sb_150.verdict)), 4),
        "delta_known_macro_f1_vs_0s_sub": round(f1_150 - f1_0_sub, 4),
        "delta_benign_fpr_vs_0s_sub": round(fpr_150 - fpr_0_sub, 4),
        "delta_unknown_leakage_vs_0s_sub": round(lk_150 - lk_0_sub, 4),
    }
    return rows, boundary_diag


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ROBUSTNESS_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_robustness(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    base_ev: pl.DataFrame | None = None,
) -> dict[str, object]:
    """Run all 6 robustness suites R1-R6 (5 levels each) and write ``outputs/eval/robustness.{csv,json}``."""
    scorer = scorer or Scorer(cfg)
    th = th or load_thresholds(cfg.pipeline.thresholds_file)
    va = va or load_windows(cfg, ("val",), purpose="robustness-val")
    te = te or load_windows(cfg, ("report_test",), purpose="robustness-report-test")
    names = classes(cfg)
    ev = base_ev if base_ev is not None else _load_split_events(cfg, te.meta["window_id"].to_list())

    all_rows: list[dict[str, object]] = []
    all_rows.extend(_r1_event_dropout(cfg, scorer, th, te, ev, names, cfg.seed))
    all_rows.extend(_r2_string_blackout(cfg, scorer, th, te, names, cfg.seed))
    all_rows.extend(_r3_beacon_jitter(cfg, scorer, th, va, names, cfg.seed))
    all_rows.extend(_r4_background_noise(cfg, scorer, th, te, va, ev, names, cfg.seed))
    all_rows.extend(_r5_field_corruption(cfg, scorer, th, te, ev, names, cfg.seed))
    r6_rows, r6_boundary_150s = _r6_ip_and_clock_shift(cfg, scorer, th, te, ev, names)
    all_rows.extend(r6_rows)

    r6_max_flip = max((float(r["flip_rate"]) for r in r6_rows), default=0.0)
    out_dir = cfg.paths.outputs / "eval"
    _write_csv(out_dir / "robustness.csv", all_rows)
    payload = stamp(
        cfg,
        rows=all_rows,
        r6_max_flip_rate=round(r6_max_flip, 6),
        r6_zero_flip_passed=bool(r6_max_flip == 0.0),
        r6_boundary_shift_150s=r6_boundary_150s,
        r1_r5_recompute_all_6_context_cols=True,
        l0_uses_full_presubsampling_images=True,
        r1_r5_perturb_full_presubsampling_images=True,
    )
    write_json(out_dir / "robustness.json", payload)
    logger.bind(rows=len(all_rows), r6_max_flip=r6_max_flip).info("robustness suite complete")
    return payload
