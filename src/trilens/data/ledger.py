"""The project-wide fine-tuning ledger: at most ``cap`` labelled training items across every model, enforced in code.

Every item that receives a gradient update (host-windows for the conn model and its baselines, strings for the LoRA
model and its baseline) must be registered here first; training code calls :meth:`Ledger.require` and refuses to
run on anything unregistered. Validation and test items are not training items and are not counted (D-LEDGER).
"""

import json
from pathlib import Path

from loguru import logger

from trilens.utils.config import LedgerConfig


class LedgerError(RuntimeError):
    """Raised when a registration would exceed the cap or an allocation, or training uses unregistered items."""


class Ledger:
    """JSON-backed registry of training items per consumer pool ("windows", "strings", "reserved")."""

    def __init__(self, path: Path, cfg: LedgerConfig) -> None:
        """Load the ledger at ``path`` (empty if absent)."""
        self.path = path
        self.cfg = cfg
        self.items: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8"))["items"] if path.exists() else {}

    def _allocation(self, pool: str) -> int:
        alloc = {"windows": self.cfg.windows, "strings": self.cfg.strings, "reserved": self.cfg.reserved}
        if pool not in alloc:
            raise LedgerError(f"unknown ledger pool {pool!r}")
        return alloc[pool]

    def total(self) -> int:
        """Distinct registered items across all pools."""
        return len({i for ids in self.items.values() for i in ids})

    def register(self, pool: str, ids: list[str]) -> None:
        """Replace the items of one pool, refusing if the pool allocation or the project cap would be exceeded."""
        if len(set(ids)) != len(ids):
            raise LedgerError(f"duplicate ids in {pool} registration")
        if len(ids) > self._allocation(pool):
            raise LedgerError(f"{pool}: {len(ids)} items exceed the allocation of {self._allocation(pool)}")
        others = {i for p, v in self.items.items() if p != pool for i in v}
        if len(others | set(ids)) > self.cfg.cap:
            raise LedgerError(f"registering {len(ids)} {pool} items would exceed the project cap of {self.cfg.cap}")
        self.items[pool] = sorted(ids)
        logger.bind(pool=pool, items=len(ids), total=self.total(), cap=self.cfg.cap).info("ledger pool registered")

    def require(self, pool: str, ids: list[str]) -> None:
        """Fail unless every id is registered in ``pool`` (called by every training loop before its first step)."""
        known = set(self.items.get(pool, []))
        missing = [i for i in ids if i not in known]
        if missing:
            raise LedgerError(f"{len(missing)} training items not in the {pool} ledger, e.g. {missing[:3]}")

    def save(self) -> None:
        """Write the ledger with per-pool counts (committed evidence)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = {"cap": self.cfg.cap, "total": self.total(),
                "counts": {p: len(v) for p, v in sorted(self.items.items())}, "items": self.items}
        self.path.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")
