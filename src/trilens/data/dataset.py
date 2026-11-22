"""Load processed host-windows as model-ready arrays, with the test-access rules enforced in code.

``report_test`` is the intermediate report's test split (every access is appended to outputs/test_access.jsonl);
``sealed_test`` is the one final test and refuses to load unless TRILENS_UNSEAL=final-test is set.
"""

import json
import os
from datetime import UTC, datetime
from typing import Self

import numpy as np
import polars as pl
import torch
from loguru import logger
from pydantic import BaseModel, ConfigDict, model_validator

from trilens.data.windows import CONTEXT, event_feature_names, featurise
from trilens.utils.config import Config
from trilens.utils.provenance import git_sha

UNKNOWN = -1


class SealedSplitError(PermissionError):
    """Raised when code tries to read the sealed final-test split without the explicit unseal switch."""


def classes(cfg: Config) -> list[str]:
    """Closed-set label space of the conn model: normal plus the known attack families (index 0 = normal)."""
    return ["normal", *cfg.data.known_families]


class WindowSet(BaseModel):
    """Windows of one or more splits: per-window event matrices, context vectors, labels and metadata."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    meta: pl.DataFrame
    events: list[np.ndarray]
    context: np.ndarray
    y: np.ndarray

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        n, n_f = self.meta.height, len(event_feature_names())
        if not len(self.events) == len(self.context) == len(self.y) == n:
            raise ValueError(f"{n} windows but {len(self.events)} event sets, {len(self.context)} contexts, "
                             f"{len(self.y)} labels")
        if self.context.shape[1:] != (len(CONTEXT),) or self.y.dtype != np.int64:
            raise ValueError(f"context shape {self.context.shape} / label dtype {self.y.dtype} not as expected")
        bad = [i for i, e in enumerate(self.events) if e.ndim != 2 or e.shape[0] == 0 or e.shape[1] != n_f]
        if bad:
            raise ValueError(f"{len(bad)} windows have no events or not {n_f} features (first: {bad[0]})")
        return self

    def __len__(self) -> int:
        """Number of windows."""
        return self.meta.height


def log_test_access(cfg: Config, split: str, purpose: str) -> None:
    """Append one line per test-split read (who/what/when) to outputs/test_access.jsonl."""
    path = cfg.paths.outputs / "test_access.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"utc": datetime.now(UTC).isoformat(timespec="seconds"), "split": split, "purpose": purpose,
           "git_sha": git_sha()}
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row) + "\n")


def load_windows(cfg: Config, split_names: tuple[str, ...], purpose: str) -> WindowSet:
    """Load and featurise the windows of the given splits (featurisation is the same code the demo runs)."""
    if "sealed_test" in split_names and os.environ.get("TRILENS_UNSEAL") != "final-test":
        raise SealedSplitError("sealed_test is reserved for the single final test (set TRILENS_UNSEAL=final-test)")
    for s in split_names:
        if s in ("report_test", "sealed_test"):
            log_test_access(cfg, s, purpose)
    proc = cfg.paths.processed
    meta = pl.read_parquet(proc / "windows.parquet").filter(pl.col("split").is_in(split_names)).sort("window_id")
    ev = (pl.scan_parquet(proc / "events.parquet").filter(pl.col("window_id").is_in(meta["window_id"].implode()))
          .sort("window_id", "pos").collect())
    names = classes(cfg)
    y = np.array([names.index(f) if c == "attack" and f in names else (0 if c == "normal" else UNKNOWN)
                  for c, f in meta.select("category", "family").iter_rows()], dtype=np.int64)
    logger.bind(splits=list(split_names), windows=meta.height, events=ev.height, purpose=purpose).info("windows loaded")
    return window_set(meta, ev, cfg.data.local_networks, y)


def window_set(meta: pl.DataFrame, ev: pl.DataFrame, networks: list[str], y: np.ndarray) -> WindowSet:
    """Featurise events (sorted by window_id, pos; same order as ``meta``) into a WindowSet. Shared with the demo."""
    feats = featurise(ev, networks)
    bounds = np.cumsum([0, *ev.group_by("window_id", maintain_order=True).len()["len"].to_list()])
    events = [feats[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    return WindowSet(meta=meta, events=events, context=meta.select(CONTEXT).to_numpy().astype(np.float32), y=y)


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


def augment(e: np.ndarray, rng: np.random.Generator, crop_min: float, dropout: float) -> np.ndarray:
    """Train-only augmentation: random contiguous crop (>= crop_min of events), then random event dropout."""
    n = len(e)
    if n > 1:
        keep = rng.integers(max(1, int(np.ceil(crop_min * n))), n + 1)
        start = rng.integers(0, n - keep + 1)
        e = e[start: start + keep]
    if len(e) > 1 and dropout > 0:
        mask = rng.random(len(e)) >= dropout
        if mask.any():
            e = e[mask]
    return e
