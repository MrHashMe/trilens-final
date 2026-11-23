"""Tier 0: transparent rules kept apart from the learned models (configs/rules.toml).

Rules inspect only a window's prefixed strings and host. Window-level indicator rules (``action="malicious"``)
carry an explicit ``family_hint`` and MITRE ATT&CK ``tactic``; host allowlist rules (``action="normal"``) override
indicators for vetted hosts; string-only allowlist rules (``action="ignore_string"``, e.g. ``A002`` for RFC 6762
mDNS and reverse DNS) strip local infrastructure names from text scoring without suppressing traffic views.
"""

import json
import tomllib
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from trilens.utils.config import StrictModel

RuleAction = Literal["malicious", "normal", "ignore_string"]
RuleField = Literal["ua", "uri", "dns", "tls", "weird", "host"]
MatchMode = Literal["contains", "suffix", "exact"]


class Rule(StrictModel):
    """One deterministic rule over window strings (case-insensitive) or one host allowlist entry."""

    id: str = Field(pattern=r"^[A-Z]\d{3}$")
    action: RuleAction
    field: RuleField
    match_mode: MatchMode = "contains"
    contains: list[str]
    family_hint: str | None = None
    tactic: str | None = None
    rationale: str

    @model_validator(mode="after")
    def _validate_rule(self) -> Self:
        allow_empty = self.field == "host" and self.action == "normal"
        if not allow_empty and (not self.contains or not all(self.contains)):
            raise ValueError(f"{self.id}: active rules need at least one non-empty pattern")
        if self.action == "ignore_string" and self.field == "host":
            raise ValueError(f"{self.id}: ignore_string rules cannot target field='host'")
        return self


class RuleSet(StrictModel):
    """Validated contents of configs/rules.toml."""

    rules: list[Rule]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [r.id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("RuleSet contains duplicate rule IDs")
        return self


def load_rules(path: Path = Path("configs/rules.toml")) -> RuleSet:
    """Read and validate the rule file."""
    with path.open("rb") as fh:
        return RuleSet.model_validate_json(json.dumps(tomllib.load(fh)))


def _matches_value(value: str, patterns: list[str], mode: MatchMode, field: RuleField) -> bool:
    """Case-insensitive match according to ``mode`` (normalising trailing DNS root dot; preserves raw URI bytes)."""
    v = value.lower().rstrip(".") if field == "dns" else value.lower()
    if mode == "exact":
        return any(v == (p.lower().rstrip(".") if field == "dns" else p.lower()) for p in patterns)
    if mode == "suffix":
        for p in patterns:
            suf = p.lower().rstrip(".") if field == "dns" else p.lower()
            if v.endswith(suf) and len(v) > len(suf):
                return True
        return False
    return any(p.lower() in v for p in patterns)


def match(rules: RuleSet, strings: list[str], host: str | None) -> list[Rule]:
    r"""Window-level decision rules that fire for one window (allowlist ``normal`` rules first, then by id).

    Inspects raw prefixed window strings BEFORE display control-character stripping so rules such as ``R004``
    reliably catch raw NUL bytes (``\x00`` / ``%00``) in HTTP URIs. String-only allowlist rules
    (``action == "ignore_string"``) are excluded here so they never suppress traffic-view detections; use
    :func:`filter_allowlisted_strings` before text scoring.
    """
    hits: list[Rule] = []
    for r in rules.rules:
        if r.action == "ignore_string":
            continue
        if r.field == "host":
            if host is not None and host in r.contains:
                hits.append(r)
            continue
        prefix = f"[{r.field}] "
        values = [s[len(prefix):] for s in strings if s.startswith(prefix)]
        if any(_matches_value(v, r.contains, r.match_mode, r.field) for v in values):
            hits.append(r)
    return sorted(hits, key=lambda r: (r.action != "normal", r.id))


def is_string_allowlisted(rules: RuleSet, text: str) -> bool:
    """Return True if a single prefixed window string is excluded from text scoring by an ``ignore_string`` rule."""
    for r in rules.rules:
        if r.action != "ignore_string":
            continue
        prefix = f"[{r.field}] "
        if text.startswith(prefix) and _matches_value(text[len(prefix):], r.contains, r.match_mode, r.field):
            return True
    return False


def filter_allowlisted_strings(rules: RuleSet, strings: list[str]) -> tuple[list[str], list[str]]:
    """Remove ``ignore_string``-matched strings before text scoring; return (kept_strings, triggered_rule_ids)."""
    ignore_rules = [r for r in rules.rules if r.action == "ignore_string"]
    if not ignore_rules or not strings:
        return list(strings), []
    kept: list[str] = []
    triggered: set[str] = set()
    for s in strings:
        matched_ids = [
            r.id
            for r in ignore_rules
            if s.startswith(f"[{r.field}] ")
            and _matches_value(s[len(r.field) + 3:], r.contains, r.match_mode, r.field)
        ]
        if matched_ids:
            triggered.update(matched_ids)
        else:
            kept.append(s)
    return kept, sorted(triggered)


def format_rule_hit(rule: Rule) -> str:
    """Encode a window-level Rule hit for tabular/array pipelines (backward-compatible with ``ID:action``)."""
    if rule.family_hint:
        return f"{rule.id}:{rule.action}:{rule.family_hint}"
    return f"{rule.id}:{rule.action}"


def parse_rule_hit(hit: str) -> tuple[str, str, str | None]:
    """Decode ``ID:action`` or ``ID:action:family_hint`` into ``(rule_id, action, family_hint)``."""
    parts = hit.split(":")
    if len(parts) >= 3 and parts[2]:
        return parts[0], parts[1], parts[2]
    return parts[0], parts[1], None
