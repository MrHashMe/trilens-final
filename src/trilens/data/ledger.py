"""The project-wide fine-tuning ledger: at most ``cap`` labelled training items across every model, enforced in code.

Every item that receives a gradient update (host-windows, strings, hard negatives, hand-labelled windows,
feedback reservoir items) must be registered here first using unified canonical namespace-prefixed IDs
(``<dataset>:<orig_h>|<slot>`` for windows, ``str:<...>`` for strings). Training code calls
:meth:`Ledger.require` before step 0 and refuses to run on anything unregistered. Once a pool is registered
(or locked at Gate G0), silent ID replacement is refused by the anti-swap guard.
"""

import json
import os
from pathlib import Path

from loguru import logger

from trilens.utils.config import LedgerConfig

POOLS = (
    "windows",
    "strings",
    "hard_neg_strings",
    "hand_labelled_windows",
    "feedback_reservoir",
    "reserved",
)
SUPERVISED_POOLS = (
    "windows",
    "strings",
    "hard_neg_strings",
    "hand_labelled_windows",
    "feedback_reservoir",
)
WINDOW_POOLS = (
    "windows",
    "hand_labelled_windows",
    "feedback_reservoir",
)
KNOWN_WINDOW_PREFIXES = ("toniot:", "cic2017:", "uwf:", "synthetic:", "live:")


class LedgerError(RuntimeError):
    """Raised when a registration would violate caps/allocations/anti-swap, or training uses unregistered items."""


def canonical_window_id(window_id: str, dataset: str = "toniot") -> str:
    """Normalise a window identifier to canonical ``<dataset>:<orig_h>|<slot>`` form.

    Uses explicit dataset prefixes rather than checking ``":" in window_id`` so IPv6
    host addresses (e.g. ``fe80::1087:c341:7263:ead3|5180734``) are properly prefixed.
    """
    if window_id.startswith(KNOWN_WINDOW_PREFIXES):
        return window_id
    return f"{dataset}:{window_id}"


def canonical_window_ids(window_ids: list[str], dataset: str = "toniot") -> list[str]:
    """Normalise a list of window identifiers to canonical ``<dataset>:<orig_h>|<slot>`` form."""
    return [canonical_window_id(wid, dataset=dataset) for wid in window_ids]


class Ledger:
    """JSON-backed registry of supervised training items per pool with anti-swap and 10k-cap guards."""

    def __init__(self, path: Path, cfg: LedgerConfig) -> None:
        """Load the ledger at ``path`` (empty and unlocked if absent)."""
        self.path = path
        self.cfg = cfg
        self.items: dict[str, list[str]] = {}
        self.locked: bool = False
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.items = dict(raw.get("items", {}))
            self.locked = bool(raw.get("locked", False))

    def _allocation(self, pool: str) -> int:
        alloc = {
            "windows": self.cfg.windows,
            "strings": self.cfg.strings,
            "hard_neg_strings": self.cfg.hard_neg_strings,
            "hand_labelled_windows": self.cfg.hand_labelled_windows,
            "feedback_reservoir": self.cfg.feedback_reservoir,
            "reserved": self.cfg.reserved,
        }
        if pool not in alloc:
            raise LedgerError(f"unknown ledger pool {pool!r}")
        return alloc[pool]

    def total(self) -> int:
        """Distinct registered items across all pools (set-union deduplicated)."""
        return len({i for ids in self.items.values() for i in ids})

    def planned_total(self) -> int:
        """Distinct registered items across active supervised pools (excluding safety reserve)."""
        return len({i for p, ids in self.items.items() if p in SUPERVISED_POOLS for i in ids})

    def lock(self) -> None:
        """Lock the ledger (Gate G0): forbids replacing already-registered pools."""
        self.locked = True
        logger.bind(total=self.total(), cap=self.cfg.cap).info("ledger locked (Gate G0)")

    def register(self, pool: str, ids: list[str], *, allow_rebuild: bool = False) -> None:
        """Register the items of one pool, enforcing uniqueness, pool allocation, anti-swap, and 10k cap.

        Silent replacement of an already-populated pool is rejected unless ``allow_rebuild=True`` or
        ``TRILENS_REBUILD_LEDGER=1`` is set AND the ledger is not locked.
        """
        if len(set(ids)) != len(ids):
            raise LedgerError(f"duplicate ids in {pool} registration")
        alloc = self._allocation(pool)
        if len(ids) > alloc:
            raise LedgerError(f"{pool}: {len(ids)} items exceed the allocation of {alloc}")

        sorted_ids = sorted(ids)
        existing = self.items.get(pool)
        if existing and existing != sorted_ids:
            rebuild_env = os.environ.get("TRILENS_REBUILD_LEDGER") == "1"
            if self.locked:
                raise LedgerError(
                    f"anti-swap guard: ledger is locked (Gate G0); refusing to replace pool {pool!r}"
                )
            if not (allow_rebuild or rebuild_env):
                raise LedgerError(
                    f"anti-swap guard: pool {pool!r} already has {len(existing)} items; "
                    "set TRILENS_REBUILD_LEDGER=1 to perform the one-time Phase-0 rebuild"
                )
            logger.bind(pool=pool, old=len(existing), new=len(sorted_ids)).warning("rebuilding ledger pool")

        others = {i for p, v in self.items.items() if p != pool for i in v}
        new_union = others | set(sorted_ids)
        if len(new_union) > self.cfg.cap:
            raise LedgerError(
                f"registering {len(sorted_ids)} {pool} items would exceed the project cap of {self.cfg.cap}"
            )
        if pool in SUPERVISED_POOLS:
            other_sup = {i for p, v in self.items.items() if p != pool and p in SUPERVISED_POOLS for i in v}
            if len(other_sup | set(sorted_ids)) > self.cfg.planned_supervised:
                raise LedgerError(
                    f"registering {len(sorted_ids)} {pool} items would exceed planned supervised budget "
                    f"{self.cfg.planned_supervised}"
                )

        self.items[pool] = sorted_ids
        logger.bind(pool=pool, items=len(sorted_ids), total=self.total(), cap=self.cfg.cap).info(
            "ledger pool registered"
        )

    def add(self, pool: str, new_ids: list[str]) -> int:
        """Monotonically append new items to a pool (never drops existing IDs; honours anti-swap and caps)."""
        alloc = self._allocation(pool)
        existing = set(self.items.get(pool, []))
        merged = sorted(existing | set(new_ids))
        if len(merged) > alloc:
            raise LedgerError(f"{pool}: {len(merged)} items exceed the allocation of {alloc}")
        others = {i for p, v in self.items.items() if p != pool for i in v}
        if len(others | set(merged)) > self.cfg.cap:
            raise LedgerError(f"adding to {pool} would exceed the project cap of {self.cfg.cap}")
        if pool in SUPERVISED_POOLS:
            other_sup = {i for p, v in self.items.items() if p != pool and p in SUPERVISED_POOLS for i in v}
            if len(other_sup | set(merged)) > self.cfg.planned_supervised:
                raise LedgerError(
                    f"adding to {pool} would exceed planned supervised budget {self.cfg.planned_supervised}"
                )
        added = len(merged) - len(existing)
        self.items[pool] = merged
        logger.bind(pool=pool, added=added, items=len(merged), total=self.total(), cap=self.cfg.cap).info(
            "ledger pool appended"
        )
        return added

    def require(self, pool: str, ids: list[str], *, pools: tuple[str, ...] | None = None) -> None:
        """Fail unless every id is registered in ``pool`` (or in any of ``pools`` when union-training).

        Called by every supervised training loop before its first gradient step.
        """
        check_pools = pools if pools is not None else (pool,)
        for p in check_pools:
            self._allocation(p)  # validate pool name
        known = {i for p in check_pools for i in self.items.get(p, [])}
        is_window_check = any(p in WINDOW_POOLS for p in check_pools)
        if is_window_check:
            known_canon = {canonical_window_id(i) for i in known}
            missing = [
                i
                for i in ids
                if i not in known
                and canonical_window_id(i) not in known
                and canonical_window_id(i) not in known_canon
            ]
        else:
            missing = [i for i in ids if i not in known]
        if missing:
            raise LedgerError(
                f"{len(missing)} training items not in the {'/'.join(check_pools)} ledger, e.g. {missing[:3]}"
            )

    def save(self) -> None:
        """Write the ledger with per-pool counts and lock state (committed evidence)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "cap": self.cfg.cap,
            "planned_supervised_cap": self.cfg.planned_supervised,
            "total": self.total(),
            "locked": self.locked,
            "counts": {p: len(v) for p, v in sorted(self.items.items())},
            "items": self.items,
        }
        self.path.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")
