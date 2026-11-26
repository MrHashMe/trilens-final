"""Load processed host-windows as model-ready arrays, with sealed-test and frozen-reproduction guards.

``report_test`` is the development test split (every access is appended to ``outputs/test_access.jsonl``).
``sealed_test`` and ``UWF-ZeekData24`` are the one-read final tests: before final freeze, loading either
refuses unless ``TRILENS_UNSEAL=final-test`` is set AND the git working tree is clean. After final freeze
creates ``outputs/eval/sealed_receipt.json``, plain ``just evaluate`` verifies the receipt hashes
byte-for-byte and runs in ``frozen_reproduction`` mode, logging grader reproduction reads to gitignored
``logs/repro_access.jsonl`` so committed ``outputs/test_access.jsonl`` stays immutable.
"""

import hashlib
import json
import os
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Literal, Self

import numpy as np
import polars as pl
import torch
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, model_validator

from trilens.data.windows import CONTEXT, event_feature_names, featurise
from trilens.utils.config import Config, StrictModel, config_hash
from trilens.utils.provenance import git_sha, is_working_tree_clean

UNKNOWN = -1
SEALED_SPLITS = ("sealed_test", "uwf_zeekdata24")
DNS_SERVICE_BUCKET_IDX = 1  # Branch-A TrafficImageCNN semantic bucket index for "svc:dns"
SealMode = Literal["final_unseal", "frozen_reproduction", "v1_1_post_audit_eval", "v1_2_post_audit_eval"]
AccessMode = Literal[
    "dev", "final_unseal", "frozen_reproduction", "v1_1_post_audit_eval", "v1_2_post_audit_eval"
]


class SealedSplitError(PermissionError):
    """Raised when code tries to read a sealed final-test dataset without explicit unseal approval."""


class DirtyTreeError(PermissionError):
    """Raised when ``TRILENS_UNSEAL=final-test`` is invoked on a dirty git working tree."""


class ReceiptMismatchError(PermissionError):
    """Raised when ``sealed_receipt.json`` exists but checkpoints, thresholds, or config changed."""


class SealedReceipt(StrictModel):
    """outputs/eval/sealed_receipt.json: cryptographic hash lock written at the one-time final freeze."""

    git_sha: str
    config_hash: str
    release_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    thresholds_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sealed_datasets: list[str] = Field(min_length=1)
    utc: str


def _normalized_file_sha256(path: Path) -> str:
    """SHA-256 of a text file normalized to LF line endings (matches across Windows/macOS/Linux)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def receipt_path(cfg: Config) -> Path:
    """Canonical path to ``outputs/eval/sealed_receipt.json``."""
    return cfg.paths.outputs / "eval" / "sealed_receipt.json"


def current_receipt_hashes(cfg: Config) -> dict[str, str]:
    """Compute current ``config_hash``, ``release_manifest_sha256``, and ``thresholds_sha256``."""
    manifest_p = cfg.paths.checkpoints / "release" / "manifest.json"
    thresholds_p = cfg.pipeline.thresholds_file
    if not manifest_p.is_file():
        raise ReceiptMismatchError(f"release manifest missing: {manifest_p}")
    if not thresholds_p.is_file():
        raise ReceiptMismatchError(f"thresholds file missing: {thresholds_p}")
    return {
        "config_hash": config_hash(cfg),
        "release_manifest_sha256": _normalized_file_sha256(manifest_p),
        "thresholds_sha256": _normalized_file_sha256(thresholds_p),
    }


def verify_sealed_receipt(cfg: Config) -> tuple[bool, SealedReceipt | None]:
    """Check whether ``sealed_receipt.json`` exists and matches current config/manifest/thresholds.

    Returns:
        ``(False, None)`` if no receipt exists yet (pre-freeze development).
        ``(True, receipt)`` if the receipt exists and all hashes match byte-for-byte (``frozen_reproduction``).

    Raises:
        ReceiptMismatchError: If ``sealed_receipt.json`` exists but any hash differs.
    """
    rp = receipt_path(cfg)
    if not rp.is_file():
        return False, None
    receipt = SealedReceipt.model_validate_json(rp.read_text(encoding="utf-8"))
    cur = current_receipt_hashes(cfg)
    mismatches = [
        k
        for k in ("config_hash", "release_manifest_sha256", "thresholds_sha256")
        if getattr(receipt, k) != cur[k]
    ]
    if mismatches:
        raise ReceiptMismatchError(
            f"sealed_receipt.json mismatch on {mismatches}; cannot reproduce frozen final evaluation "
            "after checkpoints, thresholds, or config changed"
        )
    return True, receipt


def write_sealed_receipt(cfg: Config, datasets: list[str] | None = None) -> SealedReceipt:
    """Write ``outputs/eval/sealed_receipt.json`` after the single approved final freeze."""
    cur = current_receipt_hashes(cfg)
    receipt = SealedReceipt(
        git_sha=git_sha(),
        config_hash=cur["config_hash"],
        release_manifest_sha256=cur["release_manifest_sha256"],
        thresholds_sha256=cur["thresholds_sha256"],
        sealed_datasets=datasets or ["sealed_test", "uwf_zeekdata24"],
        utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    rp = receipt_path(cfg)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(receipt.model_dump(), indent=1) + "\n", encoding="utf-8", newline="\n")
    logger.bind(path=rp.as_posix(), git_sha=receipt.git_sha).info("sealed receipt written")
    return receipt


def require_sealed_access(
    cfg: Config,
    dataset_name: str,
    *,
    check_clean_tree: bool = True,
    repo_root: Path | None = None,
) -> SealMode:
    """Authorise reading a sealed dataset via verified frozen receipt or clean-tree explicit unseal.

    Supports initial ``TRILENS_UNSEAL=final-test`` (``final_unseal``), ``TRILENS_UNSEAL=v1.1-post-audit``
    (``v1_1_post_audit_eval``), and ``TRILENS_UNSEAL=v1.2-final-polish`` (``v1_2_post_audit_eval``),
    each requiring a clean git working tree.

    Raises:
        ReceiptMismatchError: If ``sealed_receipt.json`` exists, hashes do not match, and no approved
            post-audit ``TRILENS_UNSEAL`` token is set.
        SealedSplitError: If no receipt exists and ``TRILENS_UNSEAL`` is unset/invalid.
        DirtyTreeError: If an unseal is invoked on a dirty git working tree.
    """
    unseal_env = os.environ.get("TRILENS_UNSEAL", "")
    if unseal_env == "v1.2-final-polish":
        if check_clean_tree:
            clean, detail = is_working_tree_clean(repo_root)
            if not clean:
                raise DirtyTreeError(
                    f"refusing v1.2 final-polish unseal of {dataset_name} on a dirty git working tree:\n{detail}"
                )
        logger.bind(dataset=dataset_name, mode="v1_2_post_audit_eval").info(
            "approved clean-tree v1.2 final-polish evaluation unseal"
        )
        return "v1_2_post_audit_eval"
    if unseal_env == "v1.1-post-audit":
        if check_clean_tree:
            clean, detail = is_working_tree_clean(repo_root)
            if not clean:
                raise DirtyTreeError(
                    f"refusing v1.1 post-audit unseal of {dataset_name} on a dirty git working tree:\n{detail}"
                )
        logger.bind(dataset=dataset_name, mode="v1_1_post_audit_eval").info(
            "approved clean-tree v1.1 post-audit evaluation unseal"
        )
        return "v1_1_post_audit_eval"
    verified, _ = verify_sealed_receipt(cfg)
    if verified:
        logger.bind(dataset=dataset_name, mode="frozen_reproduction").info(
            "verified sealed_receipt.json; allowing frozen reproduction read"
        )
        return "frozen_reproduction"
    if unseal_env != "final-test":
        raise SealedSplitError(
            f"{dataset_name} is reserved for the single final test (set TRILENS_UNSEAL=final-test on a clean git tree)"
        )
    if check_clean_tree:
        clean, detail = is_working_tree_clean(repo_root)
        if not clean:
            raise DirtyTreeError(
                f"refusing final unseal of {dataset_name} on a dirty git working tree:\n{detail}"
            )
    return "final_unseal"


def classes(cfg: Config) -> list[str]:
    """Closed-set label space of the conn model: normal plus the known attack families (index 0 = normal)."""
    return ["normal", *cfg.data.known_families]


class WindowSet(BaseModel):
    """Windows of one or more splits: event matrices, context, labels, metadata, and optional View 3 arrays."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    meta: pl.DataFrame
    events: list[np.ndarray]
    context: np.ndarray
    y: np.ndarray
    rasters: np.ndarray | None = None
    series: np.ndarray | None = None
    periodicity_peak: np.ndarray | None = None

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        n, n_f = self.meta.height, len(event_feature_names())
        if not len(self.events) == len(self.context) == len(self.y) == n:
            raise ValueError(
                f"{n} windows but {len(self.events)} event sets, {len(self.context)} contexts, "
                f"{len(self.y)} labels"
            )
        if self.context.shape[1:] != (len(CONTEXT),) or self.y.dtype != np.int64:
            raise ValueError(
                f"context shape {self.context.shape} / label dtype {self.y.dtype} not as expected"
            )
        bad = [i for i, e in enumerate(self.events) if e.ndim != 2 or e.shape[0] == 0 or e.shape[1] != n_f]
        if bad:
            raise ValueError(f"{len(bad)} windows have no events or not {n_f} features (first: {bad[0]})")
        if self.rasters is not None and len(self.rasters) != n:
            raise ValueError(f"rasters length {len(self.rasters)} != {n} windows")
        if self.series is not None and len(self.series) != n:
            raise ValueError(f"series length {len(self.series)} != {n} windows")
        if self.periodicity_peak is not None and len(self.periodicity_peak) != n:
            raise ValueError(f"periodicity_peak length {len(self.periodicity_peak)} != {n} windows")
        return self

    def __len__(self) -> int:
        """Number of windows."""
        return self.meta.height


def log_test_access(
    cfg: Config,
    split: str,
    purpose: str,
    *,
    mode: AccessMode = "dev",
) -> None:
    """Append one line per test-split read (who/what/when).

    In ``frozen_reproduction`` mode, writes to gitignored ``logs/repro_access.jsonl`` so committed
    ``outputs/test_access.jsonl`` remains byte-identical during clean grader reproduction.
    """
    path = (
        cfg.paths.logs / "repro_access.jsonl"
        if mode == "frozen_reproduction"
        else cfg.paths.outputs / "test_access.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": split,
        "purpose": purpose,
        "mode": mode,
        "git_sha": git_sha(),
    }
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row) + "\n")


def _load_traffic_images(
    proc: Path,
    window_ids: list[str],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Load and align View 3 traffic image arrays from ``traffic_images.npz`` when present."""
    npz_path = proc / "traffic_images.npz"
    if not npz_path.is_file() or not window_ids:
        return None, None, None
    data = np.load(npz_path, allow_pickle=False)
    stored_ids = data["window_ids"].astype(str).tolist()
    idx_map = {wid: i for i, wid in enumerate(stored_ids)}
    if not all(wid in idx_map for wid in window_ids):
        missing = [wid for wid in window_ids if wid not in idx_map]
        raise KeyError(f"traffic_images.npz missing {len(missing)} windows, e.g. {missing[:3]}")
    sel = np.array([idx_map[wid] for wid in window_ids], dtype=np.int64)
    rasters = np.ascontiguousarray(data["rasters"][sel], dtype=np.float32)
    series = np.ascontiguousarray(data["series"][sel], dtype=np.float32)
    peaks = (
        np.ascontiguousarray(data["periodicity_peak"][sel], dtype=np.float32)
        if "periodicity_peak" in data.files
        else None
    )
    return rasters, series, peaks


def load_windows(
    cfg: Config,
    split_names: tuple[str, ...],
    purpose: str,
    *,
    check_clean_tree: bool = True,
    repo_root: Path | None = None,
) -> WindowSet:
    """Load and featurise the windows of the given splits (featurisation is the same code the demo runs)."""
    mode: AccessMode = "dev"
    if "sealed_test" in split_names:
        mode = require_sealed_access(
            cfg,
            "sealed_test",
            check_clean_tree=check_clean_tree,
            repo_root=repo_root,
        )
    elif "report_test" in split_names:
        try:
            ok, _ = verify_sealed_receipt(cfg)
            if ok:
                mode = "frozen_reproduction"
        except ReceiptMismatchError:
            mode = "dev"
    for s in split_names:
        if s in ("report_test", "sealed_test"):
            log_mode: AccessMode = (
                mode
                if s == "sealed_test"
                else ("frozen_reproduction" if mode == "frozen_reproduction" else "dev")
            )
            log_test_access(cfg, s, purpose, mode=log_mode)
    proc = cfg.paths.processed
    meta = (
        pl.read_parquet(proc / "windows.parquet").filter(pl.col("split").is_in(split_names)).sort("window_id")
    )
    ev = (
        pl.scan_parquet(proc / "events.parquet")
        .filter(pl.col("window_id").is_in(meta["window_id"].implode()))
        .sort("window_id", "pos")
        .collect()
    )
    names = classes(cfg)
    y = np.array(
        [
            names.index(f) if c == "attack" and f in names else (0 if c == "normal" else UNKNOWN)
            for c, f in meta.select("category", "family").iter_rows()
        ],
        dtype=np.int64,
    )
    rasters, series, peaks = _load_traffic_images(proc, meta["window_id"].to_list())
    if peaks is None and "periodicity_peak" in meta.columns:
        peaks = meta["periodicity_peak"].fill_null(0.0).to_numpy().astype(np.float32)
    logger.bind(
        splits=list(split_names),
        windows=meta.height,
        events=ev.height,
        has_images=rasters is not None,
        purpose=purpose,
    ).info("windows loaded")
    return window_set(
        meta,
        ev,
        cfg.data.local_networks,
        y,
        rasters=rasters,
        series=series,
        periodicity_peak=peaks,
    )


def window_set(
    meta: pl.DataFrame,
    ev: pl.DataFrame,
    networks: list[str],
    y: np.ndarray,
    *,
    rasters: np.ndarray | None = None,
    series: np.ndarray | None = None,
    periodicity_peak: np.ndarray | None = None,
) -> WindowSet:
    """Featurise events (sorted by window_id, pos; same order as ``meta``) into a WindowSet. Shared with the demo."""
    feats = featurise(ev, networks)
    bounds = np.cumsum([0, *ev.group_by("window_id", maintain_order=True).len()["len"].to_list()])
    events = [feats[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    if periodicity_peak is None and "periodicity_peak" in meta.columns:
        periodicity_peak = meta["periodicity_peak"].fill_null(0.0).to_numpy().astype(np.float32)
    return WindowSet(
        meta=meta,
        events=events,
        context=meta.select(CONTEXT).to_numpy().astype(np.float32),
        y=y,
        rasters=rasters,
        series=series,
        periodicity_peak=periodicity_peak,
    )


def collate(events: list[np.ndarray], context: np.ndarray, max_events: int) -> tuple[torch.Tensor, ...]:
    """Pad a batch: (x [B,T,F], pad_mask [B,T] True=padding, context [B,C])."""
    t = min(max(len(e) for e in events), max_events)
    x = np.zeros((len(events), t, events[0].shape[1]), dtype=np.float32)
    pad = np.ones((len(events), t), dtype=bool)
    for i, e in enumerate(events):
        n = min(len(e), t)
        x[i, :n] = e[:n]
        pad[i, :n] = False
    return torch.from_numpy(x), torch.from_numpy(pad), torch.from_numpy(np.ascontiguousarray(context))


@cache
def _dns_dropout_indices() -> tuple[tuple[int, ...], int, int, int, int, int, int]:
    """Cached feature column indices for train-only full DNS-row & metadata dropout (v1.2.0 P1 fix)."""
    names = event_feature_names()
    zero_cols: list[int] = []
    qtype_none = -1
    rcode_none = -1
    has_dns_idx = names.index("has_dns")
    has_http_idx = names.index("has_http")
    has_ssl_idx = names.index("has_ssl")
    service_dns_idx = names.index("service=dns") if "service=dns" in names else -1
    for idx, name in enumerate(names):
        if name in ("has_dns", "dns_AA", "dns_RD", "dns_RA", "dns_rejected"):
            zero_cols.append(idx)
        elif name == "dns_qtype=none":
            qtype_none = idx
        elif name.startswith("dns_qtype="):
            zero_cols.append(idx)
        elif name == "dns_rcode=none":
            rcode_none = idx
        elif name.startswith("dns_rcode="):
            zero_cols.append(idx)
    return tuple(zero_cols), qtype_none, rcode_none, has_dns_idx, has_http_idx, has_ssl_idx, service_dns_idx


def _apply_dns_metadata_dropout(
    e: np.ndarray,
    *,
    drop_dns_rows: bool = True,
    min_non_dns_events: int = 5,
) -> tuple[np.ndarray, bool, bool]:
    """Drop ``service == "dns"`` rows (when >= ``min_non_dns_events`` remain) and zero residual DNS metadata.

    Returns ``(e_dropped, had_only_dns_strings, dns_rows_dropped)`` without mutating ``e`` in-place.
    TLS and non-DNS conn events stay intact so ``ConnTransformer`` learns DNS-absent / DoH benign traffic.
    """
    zero_cols, qtype_none, rcode_none, has_dns_idx, has_http_idx, has_ssl_idx, service_dns_idx = (
        _dns_dropout_indices()
    )
    out = np.array(e, dtype=np.float32, copy=True)
    n_f = out.shape[1]
    had_dns = bool(
        (has_dns_idx < n_f and np.any(out[:, has_dns_idx] > 0.5))
        or (0 <= service_dns_idx < n_f and np.any(out[:, service_dns_idx] > 0.5))
    )
    had_other_str = bool(
        (has_http_idx < n_f and np.any(out[:, has_http_idx] > 0.5))
        or (has_ssl_idx < n_f and np.any(out[:, has_ssl_idx] > 0.5))
    )
    dns_rows_dropped = False
    if drop_dns_rows and 0 <= service_dns_idx < n_f and len(out) > 0:
        is_dns_row = out[:, service_dns_idx] > 0.5
        n_dns = int(is_dns_row.sum())
        n_non_dns = int((~is_dns_row).sum())
        if n_dns > 0 and n_non_dns >= int(min_non_dns_events):
            out = np.ascontiguousarray(out[~is_dns_row], dtype=np.float32)
            dns_rows_dropped = True
    valid_zero = [i for i in zero_cols if i < n_f]
    if valid_zero:
        out[:, valid_zero] = 0.0
    if 0 <= qtype_none < n_f:
        out[:, qtype_none] = 1.0
    if 0 <= rcode_none < n_f:
        out[:, rcode_none] = 1.0
    return out, (had_dns and not had_other_str), dns_rows_dropped


def has_min_non_dns_events(events: list[np.ndarray], min_non_dns_events: int = 5) -> np.ndarray:
    """Boolean mask ``[N]`` marking windows with >= 1 ``service=dns`` row and >= ``min_non_dns_events`` non-DNS rows."""
    _, _, _, _, _, _, service_dns_idx = _dns_dropout_indices()
    out = np.zeros(len(events), dtype=bool)
    if service_dns_idx < 0:
        return out
    for i, e in enumerate(events):
        if e.ndim == 2 and e.shape[1] > service_dns_idx and len(e) > 0:
            is_dns = e[:, service_dns_idx] > 0.5
            if bool(is_dns.any()) and int((~is_dns).sum()) >= int(min_non_dns_events):
                out[i] = True
    return out


def augment_raster_dns_drop(
    rasters: np.ndarray,
    rng: np.random.Generator | None = None,
    has_dns_drop_prob: float = 0.0,
    *,
    dns_drop_mask: np.ndarray | None = None,
    eligible_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero TrafficImageCNN Branch-A ``svc:dns`` column (col 1) on eligible non-DNS-bearing training windows.

    Supports both batched ``[B, 3, 60, 32]`` and single ``[3, 60, 32]`` rasters without mutating input arrays.
    When ``dns_drop_mask`` is provided, applies that exact mask (e.g., from ``augment_with_context``); otherwise
    independently samples with probability ``has_dns_drop_prob`` over eligible windows (windows that contain
    both DNS density in col 1 and non-DNS service density in cols 0, 2..13).
    """
    squeeze = rasters.ndim == 3
    arr = np.array(rasters[None, ...] if squeeze else rasters, dtype=np.float32, copy=True)
    n = arr.shape[0]
    has_dns_col = arr[:, 0, :, DNS_SERVICE_BUCKET_IDX].sum(axis=1) > 1e-6
    has_non_dns_svc = (arr[:, 0, :, 0].sum(axis=1) + arr[:, 0, :, 2:14].sum(axis=(1, 2))) > 1e-6
    eligible = has_dns_col & has_non_dns_svc
    if eligible_mask is not None:
        eligible = eligible & np.asarray(eligible_mask, dtype=bool).reshape(n)
    if dns_drop_mask is not None:
        drop_flags = eligible & np.asarray(dns_drop_mask, dtype=bool).reshape(n)
    elif has_dns_drop_prob > 0.0 and rng is not None:
        drop_flags = eligible & (rng.random(n) < float(has_dns_drop_prob))
    else:
        drop_flags = np.zeros(n, dtype=bool)
    if drop_flags.any():
        arr[drop_flags, :, :, DNS_SERVICE_BUCKET_IDX] = 0.0
    if squeeze:
        return arr[0], drop_flags[:1]
    return arr, drop_flags


def augment(
    e: np.ndarray,
    rng: np.random.Generator,
    crop_min: float,
    dropout: float,
    *,
    has_dns_drop_prob: float = 0.0,
    min_non_dns_events: int = 5,
) -> np.ndarray:
    """Train-only augmentation: random contiguous crop, event dropout, and full DNS-row/metadata dropout."""
    n = len(e)
    if n > 1:
        keep = rng.integers(max(1, int(np.ceil(crop_min * n))), n + 1)
        start = rng.integers(0, n - keep + 1)
        e = e[start : start + keep]
    if len(e) > 1 and dropout > 0:
        mask = rng.random(len(e)) >= dropout
        if mask.any():
            e = e[mask]
    if has_dns_drop_prob > 0.0 and len(e) > 0 and rng.random() < has_dns_drop_prob:
        e, _, _ = _apply_dns_metadata_dropout(e, drop_dns_rows=True, min_non_dns_events=min_non_dns_events)
    return e


def augment_with_context(
    e: np.ndarray,
    ctx: np.ndarray,
    rng: np.random.Generator,
    crop_min: float,
    dropout: float,
    *,
    has_dns_drop_prob: float = 0.0,
    window_seconds: float = 300.0,
    log_dt_idx: int = 8,
    rel_t_idx: int = 11,
    min_non_dns_events: int = 5,
    return_dns_dropped: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, bool]:
    """Augment an event sequence and recompute context + inter-arrival features on-the-fly.

    Prevents context features from bypassing event-crop/dropout regularization (Spec §2.3) and simulates
    missing ``dns.log`` / DoH captures via ``has_dns_drop_prob`` (v1.2.0 P1 fix: physically drops
    ``service == "dns"`` rows when >= ``min_non_dns_events`` non-DNS events remain, rebuilds ``log_dt`` /
    ``log_events`` / ``log_span_s`` / distinct counts, and optionally returns ``dns_rows_dropped`` so
    ``TrafficImageCNN`` zeroes Branch-A DNS col 1 in sync).
    """
    n_orig = len(e)
    e_aug = augment(e, rng, crop_min, dropout, has_dns_drop_prob=0.0)
    ctx_aug = np.array(ctx, dtype=np.float32, copy=True)
    orig_events_raw = float(np.expm1(max(0.0, float(ctx_aug[0])))) if ctx_aug.shape[0] > 0 else float(n_orig)
    dns_rows_dropped = False
    if has_dns_drop_prob > 0.0 and len(e_aug) > 0 and rng.random() < has_dns_drop_prob:
        e_aug, only_dns_str, dns_rows_dropped = _apply_dns_metadata_dropout(
            e_aug,
            drop_dns_rows=True,
            min_non_dns_events=min_non_dns_events,
        )
        if only_dns_str and ctx_aug.shape[0] > 5:
            ctx_aug[5] = np.float32(0.0)
        if dns_rows_dropped:
            if (
                orig_events_raw <= float(n_orig) + 0.5
                and len(e_aug) > 1
                and e_aug.shape[1] > max(log_dt_idx, rel_t_idx)
            ):
                rel_v = e_aug[:, rel_t_idx]
                if float(rel_v.max() - rel_v.min()) > 0.0:
                    dts = np.diff(rel_v, prepend=rel_v[0]) * float(window_seconds)
                    e_aug[:, log_dt_idx] = np.log1p(np.maximum(dts, 0.0)).astype(np.float32)
                else:
                    e_aug[0, log_dt_idx] = 0.0
            elif len(e_aug) > 0 and e_aug.shape[1] > log_dt_idx:
                e_aug[0, log_dt_idx] = 0.0
            if ctx_aug.shape[0] > 1:
                orig_rh = float(np.expm1(max(0.0, float(ctx_aug[1]))))
                if orig_rh >= 2.0:
                    ctx_aug[1] = np.float32(np.log1p(max(1.0, orig_rh - 1.0)))
            if ctx_aug.shape[0] > 2:
                orig_rp = float(np.expm1(max(0.0, float(ctx_aug[2]))))
                if orig_rp >= 2.0:
                    ctx_aug[2] = np.float32(np.log1p(max(1.0, orig_rp - 1.0)))
    if n_orig > 0 and len(e_aug) != n_orig:
        frac = len(e_aug) / float(n_orig)
        ctx_aug[0] = np.float32(np.log1p(max(1.0, orig_events_raw * frac)))
        if e_aug.shape[1] > rel_t_idx and len(e_aug) > 1:
            rel_vals = e_aug[:, rel_t_idx]
            span_s = max(0.0, float(rel_vals.max() - rel_vals.min()) * window_seconds)
        elif len(e_aug) > 1 and e_aug.shape[1] > log_dt_idx:
            span_s = max(0.0, float(np.expm1(np.clip(e_aug[1:, log_dt_idx], 0.0, 20.0)).sum()))
        else:
            span_s = 0.0
        ctx_aug[4] = np.float32(np.log1p(span_s))
    if return_dns_dropped:
        return e_aug, ctx_aug, dns_rows_dropped
    return e_aug, ctx_aug
