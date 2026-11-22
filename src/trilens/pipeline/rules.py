"""Tier 0: transparent rules kept apart from the learned models (configs/rules.toml).

Rules see only a window's prefixed strings and host. A rule hit makes the verdict ``malicious`` (indicator) or
``normal`` (allowlist) with the rule id as evidence; the learned scores are still reported alongside.
"""

import json
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from trilens.utils.config import StrictModel


class Rule(StrictModel):
    """One substring rule over window strings (case-insensitive) or one host allowlist entry."""

    id: str = Field(pattern=r"^[A-Z]\d{3}$")
    action: Literal["malicious", "normal"]
    field: Literal["ua", "uri", "dns", "tls", "host"]
    contains: list[str]
    tactic: str | None = None
    rationale: str

    @model_validator(mode="after")
    def _needles(self) -> Rule:
        if self.field != "host" and (not self.contains or not all(self.contains)):  # empty allowlists are fine
            raise ValueError(f"{self.id}: indicator rules need at least one non-empty substring")
        return self


class RuleSet(StrictModel):
    """configs/rules.toml."""

    rules: list[Rule]


def load_rules(path: Path = Path("configs/rules.toml")) -> RuleSet:
    """Read and validate the rule file."""
    with path.open("rb") as fh:
        return RuleSet.model_validate_json(json.dumps(tomllib.load(fh)))


def match(rules: RuleSet, strings: list[str], host: str | None) -> list[Rule]:
    """Rules that fire for one window, allowlist rules first."""
    hits = []
    for r in rules.rules:
        if r.field == "host":
            if host is not None and host in r.contains:
                hits.append(r)
            continue
        prefix = f"[{r.field}] "
        values = [s[len(prefix):].lower() for s in strings if s.startswith(prefix)]
        if any(needle.lower() in v for v in values for needle in r.contains):
            hits.append(r)
    return sorted(hits, key=lambda r: (r.action != "normal", r.id))
