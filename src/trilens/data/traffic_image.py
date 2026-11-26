"""Dual-branch 2D traffic image & 1s temporal-spectral builder (Modality 3).

Built from 100% of raw host-window connection records BEFORE ``sample_events()`` caps windows to 256 events and
BEFORE raw chunks are freed. Preserves exact wall-clock bursts, un-subsampled failure rates, and full 300-second
1s-resolution periodicity (exposing 90 +/- 4s C2 beacons) while remaining strictly identity-free (zero exact port
identities, zero IP addresses, zero absolute dates).
"""

import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

RASTER_SHAPE = (3, 60, 32)
SERIES_SHAPE = (2, 300)
N_TIME_BINS = 60
N_BUCKETS = 32
N_SECONDS = 300
N_AUTOCORR_LAGS = 150
AUTOCORR_SIGMA = 2.5
PERIODICITY_MIN_LAG = 15  # lags 15..150s (1-indexed) avoid trivial short-lag smoothing overlap

# Explicitly enumerated 32 identity-free semantic buckets (Spec §3.2 — zero exact port identities).
IMAGE_SERVICES = (
    "none",
    "dns",
    "http",
    "ssl",
    "ftp",
    "ssh",
    "smtp",
    "dhcp",
    "ntp",
    "smb",
    "dce_rpc",
    "irc",
    "rdp",
    "other_service",
)
IMAGE_PROTOS = ("tcp", "udp", "icmp_or_other")
IMAGE_PORT_RANGES = ("port:well_known", "port:registered", "port:ephemeral")
IMAGE_STATES = (
    "state:SF",
    "state:S0",
    "state:REJ",
    "state:RSTO_RSTR",
    "state:SH_SHR_S1_S3",
    "state:OTH_none",
)
IMAGE_BYTE_BINS = (
    "bytes:0B",
    "bytes:1_100B",
    "bytes:101B_1KB",
    "bytes:1KB_10KB",
    "bytes:10KB_100KB",
    "bytes:>100KB",
)
BUCKET_NAMES: tuple[str, ...] = (
    *[f"svc:{s}" for s in IMAGE_SERVICES],
    *[f"proto:{p}" for p in IMAGE_PROTOS],
    *IMAGE_PORT_RANGES,
    *IMAGE_STATES,
    *IMAGE_BYTE_BINS,
)
CHANNEL_NAMES = ("density", "byte_asymmetry", "outcome_failure")

_KNOWN_SERVICES = IMAGE_SERVICES[1:-1]  # dns .. rdp (indices 1..12)
_LOG_DENSITY_SCALE = float(np.log1p(10_000.0))


class TrafficImageBatch(NamedTuple):
    """Per-window Dual-Branch Modality-3 tensors, cheap periodicity scalar, and deterministic image hashes."""

    window_ids: list[str]
    rasters: np.ndarray  # [N, 3, 60, 32] float32
    series: np.ndarray  # [N, 2, 300] float32 ([log1p(count_s), log1p(bytes_s)])
    periodicity_peak: np.ndarray  # [N] float32
    image_hashes: list[str]  # [N] 24-char sha256 digest of quantized (raster, series)


def _gaussian_kernel(sigma: float = AUTOCORR_SIGMA) -> np.ndarray:
    radius = int(np.ceil(3.0 * sigma))
    k = np.arange(-radius, radius + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (k / sigma) ** 2)
    return (kern / kern.sum()).astype(np.float32)


_SMOOTH_KERNEL = _gaussian_kernel(AUTOCORR_SIGMA)


def lag_autocorrelation(arrival_series: np.ndarray, sigma: float = AUTOCORR_SIGMA) -> np.ndarray:
    """Normalized global-energy lag autocorrelation R_a(tau) for lags 1..150s over [..., 300] arrival series.

    Applies gentle Gaussian smoothing (sigma=2.5s) before computing mean-centered global-energy autocorrelation
    via FFT so 90 +/- 4s jittered C2 beacons produce high-SNR peaks while random Poisson traffic stays < 0.35.

    Args:
        arrival_series: Array of shape ``[N, 300]`` or ``[300]`` containing ``log1p(count_s)``.
        sigma: Gaussian smoothing width in seconds (0 disables smoothing).

    Returns:
        Array of shape ``[N, 150]`` (or ``[150]`` for 1D input) with lags ``tau = 1..150``.
    """
    squeeze = arrival_series.ndim == 1
    a = np.atleast_2d(np.asarray(arrival_series, dtype=np.float32))
    if a.shape[0] == 0:
        return np.zeros((0, N_AUTOCORR_LAGS), dtype=np.float32)
    if sigma > 0:
        kern = _SMOOTH_KERNEL if sigma == AUTOCORR_SIGMA else _gaussian_kernel(sigma)
        pad = len(kern) // 2
        padded = np.pad(a, ((0, 0), (pad, pad)), mode="constant")
        # Vectorized sliding-window dot product over all windows at once.
        windows = np.lib.stride_tricks.sliding_window_view(padded, len(kern), axis=-1)
        a_s = np.tensordot(windows, kern, axes=([-1], [0])).astype(np.float32)
    else:
        a_s = a
    a_c = a_s - a_s.mean(axis=-1, keepdims=True)
    energy = (a_c * a_c).sum(axis=-1, keepdims=True)
    # Zero-padded FFT computes exact linear autocorrelation in O(N log N).
    n_fft = 1024
    spec = np.fft.rfft(a_c, n=n_fft, axis=-1)
    acf_full = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=-1)[:, 1 : N_AUTOCORR_LAGS + 1]
    nonzero_secs = (a > 0.0).sum(axis=-1, keepdims=True)
    valid = (energy > 1e-8) & (nonzero_secs >= 2)
    r_a = np.where(valid, acf_full / np.maximum(energy, 1e-8), 0.0).astype(np.float32)
    r_a = np.clip(r_a, -1.0, 1.0)
    return r_a[0] if squeeze else r_a


def compute_periodicity_peak(series: np.ndarray) -> np.ndarray:
    """Cheap O(N) periodicity peak scalar ``max_{tau in [15, 150]} R_a(tau)`` for Tier-1 bypass & features.

    Args:
        series: Array of shape ``[N, 2, 300]`` or ``[2, 300]``.

    Returns:
        Array of shape ``[N]`` (or scalar 0-d array for single-window input) clamped to ``[0.0, 1.0]``.
    """
    squeeze = series.ndim == 2
    s = series[None, ...] if squeeze else series
    if s.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    arrival = s[:, 0, :]
    r_a = lag_autocorrelation(arrival)
    # Require at least 3 distinct active seconds so 2 isolated random events never false-trigger Tier-1 bypass.
    active_secs = (arrival > 0.0).sum(axis=-1)
    peaks = np.where(active_secs >= 3, r_a[:, PERIODICITY_MIN_LAG - 1 :].max(axis=-1), 0.0)
    peaks = np.clip(peaks, 0.0, 1.0).astype(np.float32)
    return peaks[0] if squeeze else peaks


def _service_bucket_expr() -> pl.Expr:
    """Map Zeek compound service strings to bucket index 0..13 (0=none, 1..12=vocab, 13=other_service)."""
    svc = pl.col("service").str.to_lowercase()
    out = pl.lit(13, dtype=pl.Int32)
    for idx, name in reversed(list(enumerate(_KNOWN_SERVICES, start=1))):
        out = (
            pl.when(svc.str.contains(rf"(^|[,;]){name}($|[,;])"))
            .then(pl.lit(idx, dtype=pl.Int32))
            .otherwise(out)
        )
    return pl.when(svc.is_null() | (svc == "")).then(pl.lit(0, dtype=pl.Int32)).otherwise(out)


def _proto_bucket_expr() -> pl.Expr:
    """Map proto to bucket index 14 (tcp), 15 (udp), or 16 (icmp_or_other)."""
    p = pl.col("proto").str.to_lowercase()
    return (
        pl.when(p == "tcp")
        .then(pl.lit(14, dtype=pl.Int32))
        .when(p == "udp")
        .then(pl.lit(15, dtype=pl.Int32))
        .otherwise(pl.lit(16, dtype=pl.Int32))
    )


def _port_bucket_expr() -> pl.Expr:
    """Map destination port to identity-free range bucket 17 (<1024), 18 (1024..49151), or 19 (>=49152)."""
    rp = pl.col("resp_p")
    return (
        pl.when(rp < 1024)
        .then(pl.lit(17, dtype=pl.Int32))
        .when(rp <= 49151)
        .then(pl.lit(18, dtype=pl.Int32))
        .otherwise(pl.lit(19, dtype=pl.Int32))
    )


def _state_bucket_expr() -> pl.Expr:
    """Map conn_state to 6 macro-group buckets 20..25."""
    st = pl.col("conn_state")
    return (
        pl.when(st == "SF")
        .then(pl.lit(20, dtype=pl.Int32))
        .when(st == "S0")
        .then(pl.lit(21, dtype=pl.Int32))
        .when(st == "REJ")
        .then(pl.lit(22, dtype=pl.Int32))
        .when(st.is_in(["RSTO", "RSTR", "RSTOS0", "RSTRH"]))
        .then(pl.lit(23, dtype=pl.Int32))
        .when(st.is_in(["SH", "SHR", "S1", "S2", "S3"]))
        .then(pl.lit(24, dtype=pl.Int32))
        .otherwise(pl.lit(25, dtype=pl.Int32))
    )


def _byte_bucket_expr() -> pl.Expr:
    """Map total (orig_bytes + resp_bytes) into 6 magnitude buckets 26..31."""
    tot = pl.col("orig_bytes").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0) + pl.col(
        "resp_bytes"
    ).cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0)
    return (
        pl.when(tot <= 0.0)
        .then(pl.lit(26, dtype=pl.Int32))
        .when(tot <= 100.0)
        .then(pl.lit(27, dtype=pl.Int32))
        .when(tot <= 1024.0)
        .then(pl.lit(28, dtype=pl.Int32))
        .when(tot <= 10_240.0)
        .then(pl.lit(29, dtype=pl.Int32))
        .when(tot <= 102_400.0)
        .then(pl.lit(30, dtype=pl.Int32))
        .otherwise(pl.lit(31, dtype=pl.Int32))
    )


def quantized_image_hash(raster: np.ndarray, series: np.ndarray) -> str:
    """Deterministic 24-hex-char SHA-256 digest of quantized (raster, series) for full-content deduplication."""
    q_r = np.rint(np.clip(raster, -1.0, 10.0) * 1000.0).astype(np.int16)
    q_s = np.rint(np.clip(series, 0.0, 30.0) * 1000.0).astype(np.int16)
    h = hashlib.sha256(np.ascontiguousarray(q_r).tobytes())
    h.update(np.ascontiguousarray(q_s).tobytes())
    return h.hexdigest()[:24]


def build_traffic_images(df: pl.DataFrame, window_seconds: int = 300) -> TrafficImageBatch:
    """Build Dual-Branch Modality-3 rasters and 1s series from 100% of raw window rows.

    Must be invoked BEFORE ``sample_events()`` and BEFORE ``del rows`` so full-window burst density, byte
    asymmetry, failure rates, and 1s periodicity are preserved without 256-event subsampling distortion.

    Args:
        df: Raw canonical rows with ``window_id`` and ``slot`` (or ``orig_h`` and ``ts``).
        window_seconds: Window duration in seconds (default 300).

    Returns:
        ``TrafficImageBatch`` sorted by ``window_id``.
    """
    if df.height == 0:
        return TrafficImageBatch(
            window_ids=[],
            rasters=np.zeros((0, *RASTER_SHAPE), dtype=np.float32),
            series=np.zeros((0, *SERIES_SHAPE), dtype=np.float32),
            periodicity_peak=np.zeros((0,), dtype=np.float32),
            image_hashes=[],
        )

    work = df
    if "slot" not in work.columns:
        work = work.with_columns(slot=(pl.col("ts") // window_seconds).cast(pl.Int64))
    if "window_id" not in work.columns:
        work = work.with_columns(window_id=pl.col("orig_h") + "|" + pl.col("slot").cast(pl.String))

    unique_wids = work["window_id"].unique().sort()
    window_ids = unique_wids.to_list()
    n_win = len(window_ids)
    wid_map = pl.DataFrame({"window_id": unique_wids, "_widx": np.arange(n_win, dtype=np.int64)})

    proj = work.join(wid_map, on="window_id", how="inner").select(
        pl.col("_widx"),
        rel_s=(
            (pl.col("ts") - (pl.col("slot") * window_seconds).cast(pl.Float64))
            .floor()
            .clip(0.0, float(N_SECONDS - 1))
            .cast(pl.Int64)
        ),
        b0=_service_bucket_expr(),
        b1=_proto_bucket_expr(),
        b2=_port_bucket_expr(),
        b3=_state_bucket_expr(),
        b4=_byte_bucket_expr(),
        orig_b=pl.col("orig_bytes").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0),
        resp_b=pl.col("resp_bytes").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0),
        is_fail=(pl.col("conn_state").fill_null("OTH") != "SF").cast(pl.Float64),
    )

    w_idx = proj["_widx"].to_numpy()
    rel_s = proj["rel_s"].to_numpy()
    t_bin = np.minimum(rel_s // 5, N_TIME_BINS - 1)
    orig_b = proj["orig_b"].to_numpy()
    resp_b = proj["resp_b"].to_numpy()
    is_fail = proj["is_fail"].to_numpy()

    total_cells = n_win * N_TIME_BINS * N_BUCKETS
    counts = np.zeros(total_cells, dtype=np.float64)
    orig_sum = np.zeros(total_cells, dtype=np.float64)
    resp_sum = np.zeros(total_cells, dtype=np.float64)
    fail_sum = np.zeros(total_cells, dtype=np.float64)

    base_wt = (w_idx * N_TIME_BINS + t_bin) * N_BUCKETS
    for col in ("b0", "b1", "b2", "b3", "b4"):
        flat = base_wt + proj[col].to_numpy().astype(np.int64)
        counts += np.bincount(flat, minlength=total_cells)
        orig_sum += np.bincount(flat, weights=orig_b, minlength=total_cells)
        resp_sum += np.bincount(flat, weights=resp_b, minlength=total_cells)
        fail_sum += np.bincount(flat, weights=is_fail, minlength=total_cells)

    counts_3d = counts.reshape(n_win, N_TIME_BINS, N_BUCKETS)
    orig_3d = orig_sum.reshape(n_win, N_TIME_BINS, N_BUCKETS)
    resp_3d = resp_sum.reshape(n_win, N_TIME_BINS, N_BUCKETS)
    fail_3d = fail_sum.reshape(n_win, N_TIME_BINS, N_BUCKETS)

    ch0_density = np.log1p(counts_3d) / _LOG_DENSITY_SCALE
    ch1_asym = np.where(
        counts_3d > 0.0,
        np.tanh((np.log1p(orig_3d) - np.log1p(resp_3d)) / 4.0),
        0.0,
    )
    ch2_fail = np.where(counts_3d > 0.0, fail_3d / np.maximum(counts_3d, 1.0), 0.0)
    rasters = np.stack([ch0_density, ch1_asym, ch2_fail], axis=1).astype(np.float32)

    # Branch B: 1-second arrival count & total byte series over 300 bins.
    total_sec_cells = n_win * N_SECONDS
    flat_s = w_idx * N_SECONDS + rel_s
    sec_cnt = np.bincount(flat_s, minlength=total_sec_cells).reshape(n_win, N_SECONDS)
    sec_bytes = np.bincount(flat_s, weights=orig_b + resp_b, minlength=total_sec_cells).reshape(
        n_win, N_SECONDS
    )
    series = np.stack([np.log1p(sec_cnt), np.log1p(sec_bytes)], axis=1).astype(np.float32)

    peaks = compute_periodicity_peak(series)
    hashes = [quantized_image_hash(rasters[i], series[i]) for i in range(n_win)]
    return TrafficImageBatch(
        window_ids=window_ids,
        rasters=rasters,
        series=series,
        periodicity_peak=peaks,
        image_hashes=hashes,
    )


def merge_traffic_image_batches(batches: list[TrafficImageBatch]) -> TrafficImageBatch:
    """Concatenate chunked ``TrafficImageBatch`` outputs from ``prepare.py`` and sort by ``window_id``."""
    non_empty = [b for b in batches if b.window_ids]
    if not non_empty:
        return TrafficImageBatch(
            window_ids=[],
            rasters=np.zeros((0, *RASTER_SHAPE), dtype=np.float32),
            series=np.zeros((0, *SERIES_SHAPE), dtype=np.float32),
            periodicity_peak=np.zeros((0,), dtype=np.float32),
            image_hashes=[],
        )
    wids = [wid for b in non_empty for wid in b.window_ids]
    order = np.argsort(np.array(wids, dtype=object), kind="stable")
    rasters = np.concatenate([b.rasters for b in non_empty], axis=0)[order]
    series = np.concatenate([b.series for b in non_empty], axis=0)[order]
    peaks = np.concatenate([b.periodicity_peak for b in non_empty], axis=0)[order]
    hashes_all = [h for b in non_empty for h in b.image_hashes]
    return TrafficImageBatch(
        window_ids=[wids[i] for i in order],
        rasters=np.ascontiguousarray(rasters, dtype=np.float32),
        series=np.ascontiguousarray(series, dtype=np.float32),
        periodicity_peak=np.ascontiguousarray(peaks, dtype=np.float32),
        image_hashes=[hashes_all[i] for i in order],
    )


def save_traffic_images(path: Path, batch: TrafficImageBatch) -> None:
    """Persist ``TrafficImageBatch`` to a compressed ``.npz`` archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        window_ids=np.array(batch.window_ids, dtype=np.str_),
        rasters=np.ascontiguousarray(batch.rasters, dtype=np.float32),
        series=np.ascontiguousarray(batch.series, dtype=np.float32),
        periodicity_peak=np.ascontiguousarray(batch.periodicity_peak, dtype=np.float32),
        image_hashes=np.array(batch.image_hashes, dtype=np.str_),
    )


def load_traffic_images(path: Path, window_ids: list[str] | None = None) -> TrafficImageBatch:
    """Load ``traffic_images.npz``, optionally slicing and reordering to match ``window_ids``."""
    with np.load(path, allow_pickle=False) as z:
        all_wids = [str(x) for x in z["window_ids"].tolist()]
        rasters = z["rasters"].astype(np.float32)
        series = z["series"].astype(np.float32)
        peaks = z["periodicity_peak"].astype(np.float32)
        hashes = [str(x) for x in z["image_hashes"].tolist()]
    if window_ids is None:
        return TrafficImageBatch(all_wids, rasters, series, peaks, hashes)
    pos = {wid: i for i, wid in enumerate(all_wids)}
    missing = [wid for wid in window_ids if wid not in pos]
    if missing:
        raise KeyError(f"{len(missing)} window_ids missing from {path}: {missing[:3]}")
    idx = np.array([pos[wid] for wid in window_ids], dtype=np.int64)
    return TrafficImageBatch(
        window_ids=list(window_ids),
        rasters=np.ascontiguousarray(rasters[idx], dtype=np.float32),
        series=np.ascontiguousarray(series[idx], dtype=np.float32),
        periodicity_peak=np.ascontiguousarray(peaks[idx], dtype=np.float32),
        image_hashes=[hashes[i] for i in idx],
    )
