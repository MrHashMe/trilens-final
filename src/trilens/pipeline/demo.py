"""`trilens demo`, `trilens predict`, and `trilens calibrate-site`: raw Zeek logs -> validated v1.0 verdicts.

Path: streaming read_zeek -> row & ConnRecord contract validation -> host-windows (+ pre-subsample 2D traffic
images when available) -> Tier-0 rules (R001-R004, A002) + Tier-1 gate + Tri-View scoring + OOD & pre-fusion
disagreement -> frozen MiniLM ATT&CK v19.2 evidence retrieval -> templated summary & counterfactual -> strict
Pydantic v2 ``Verdict`` (``trilens.verdict/1.0``). Any unassessable input returns ``cannot_assess``, never a crash.
"""

import csv
import hashlib
import inspect
import ipaddress
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from loguru import logger
from pydantic import Field, ValidationError

from trilens.data import windows as win_mod
from trilens.data.dataset import classes, window_set
from trilens.data.samples import synthetic_inputs
from trilens.data.schema import RECORDS
from trilens.data.windows import TACTIC, local_hosts
from trilens.data.zeek import InputError, _find_labeled_conn_logs, _find_logs, read_zeek, split_rejects
from trilens.evaluation.calibration import softmax
from trilens.monitoring.monitor import SiteBaseline, calibrate_site_from_verdicts, load_baseline
from trilens.pipeline.rules import filter_allowlisted_strings, load_rules, parse_rule_hit
from trilens.pipeline.triage import (
    PolicyName,
    Scorer,
    Thresholds,
    decide,
    load_conn_only_thresholds,
    load_thresholds,
)
from trilens.pipeline.verdict import (
    SEVERITY,
    Evidence,
    PerViewScores,
    Provenance,
    Reason,
    ScoreOrigin,
    Verdict,
    VerdictLabel,
    Views,
    cannot_assess,
    make_verdict_id,
    verdict_id,
)
from trilens.retrieval.evidence import (
    EvidenceRetriever,
    render_counterfactual_hint,
    render_summary,
)
from trilens.utils.config import Config, StrictModel
from trilens.utils.provenance import stamp, write_json, write_text_atomic


class WindowSummary(StrictModel):
    """One verdict as summary.json lists it, with separated confidence semantics and optional true group."""

    window_id: str | None
    verdict: VerdictLabel
    reasons: list[Reason] = Field(min_length=1)
    family: str | None
    tactic: str | None = None
    confidence: float | None = Field(ge=0.0, le=1.0)
    class_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    review_priority: float | None = Field(default=None, ge=0.0, le=1.0)
    rule_evidence: str | None = None
    likely_family: str | None = None
    likely_family_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    events_subsampled: bool = False
    dissent_note: str | None = None
    true_group: str | None
    detail: str | None


class InputSummary(StrictModel):
    """Verdict counts, local-network coverage diagnostics, and per-window verdicts for one input."""

    input: str
    verdicts: int = Field(ge=0)
    by_verdict: dict[VerdictLabel, int]
    local_host_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    local_net_warning: str | None = None
    windows: list[WindowSummary]


class DemoSummary(StrictModel):
    """outputs/demo/summary.json: provenance stamp, thresholds in force, and every input's verdicts."""

    git_sha: str
    config_hash: str
    seed: int
    python: str
    platform: str
    libs: dict[str, str]
    utc: str
    thresholds: dict[str, float]
    provenance: Provenance
    inputs: list[InputSummary]


def _abstain(v: Verdict, source: str) -> Verdict:
    """Every abstention (anomalous or cannot_assess) is logged with its reason."""
    if v.verdict in ("anomalous", "cannot_assess"):
        logger.bind(
            input=source, window_id=v.window_id, host=v.host, reasons=v.reasons, detail=v.detail
        ).info("abstained")
    return v


def _load_benign_string_cache(cfg: Config) -> set[str]:
    """Load verified benign strings from calibrated ``site_baseline.json`` and train-only hard negatives.

    Strictly excludes ``val``/``test`` splits from ``hard_neg_strings.csv`` so Tier-1 string allowlisting
    in live inference never leaks evaluation strings.
    """
    cache: set[str] = set()
    bl_path = cfg.monitoring.baseline_file
    if bl_path.is_file():
        try:
            bl = load_baseline(bl_path)
            cache.update(bl.benign_strings)
        except OSError, ValueError, ValidationError:
            pass
    hn_path = cfg.strings.hard_neg_file
    if hn_path.is_file():
        try:
            with hn_path.open(encoding="utf-8", newline="") as fh:
                for rec in csv.DictReader(fh):
                    if rec.get("split") == "train" and rec.get("label") == "0":
                        txt = rec.get("text", "").strip()
                        if txt:
                            cache.add(txt)
        except OSError:
            pass
    return cache


class _LazyRetriever:
    """Lazy-load the frozen 22.71M MiniLM ATT&CK EvidenceRetriever only on the first escalated verdict."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._loaded = False
        self._inner: EvidenceRetriever | None = None

    @property
    def is_loaded(self) -> bool:
        """True once the underlying :class:`EvidenceRetriever` has been instantiated."""
        return self._loaded and self._inner is not None

    def retrieve_for_window(self, **kwargs: Any) -> list[Any]:
        """Instantiate the retriever on first escalated call and delegate retrieval."""
        if not self._loaded:
            self._inner = _try_load_retriever(self._cfg)
            self._loaded = True
        if self._inner is None:
            return []
        return self._inner.retrieve_for_window(**kwargs)


_DEFAULT_SAFE_CIDRS = frozenset({"10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7", "fe80::/10"})
_IPV4_MAPPED_IPV6_RE = re.compile(
    r"(?<![0-9A-Fa-f:])(?:(?:0{1,4}:){5}|(?:0{1,4}:){0,4}::)ffff:(?:\d{1,3}\.){3}\d{1,3}"
    r"(?:/\d{1,3}(?![0-9A-Za-z./_?&#-]))?(?![0-9]|\.[0-9])",
    re.IGNORECASE,
)
_IPV4_OR_CIDR_RE = re.compile(
    r"(?<![0-9.])(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2}(?![0-9A-Za-z./_?&#-]))?(?![0-9]|\.[0-9])"
)
_HEX_HEXTET_RE = re.compile(r"^[0-9A-Fa-f]{1,4}$")
# Match IPv6 (with optional CIDR) while preserving non-hextet `key:` prefixes like `src:2001:db8::1` or `host:fe80::1`.
_IPV6_OR_CIDR_RE = re.compile(
    r"(?<![0-9A-Za-z:])(?P<prefix>[0-9A-Za-z]+:)?(?P<ip>(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}"
    r"(?:/\d{1,3}(?![0-9A-Za-z./_?&#-]))?)(?![0-9A-Fa-f:])"
)


def _resolve_pseudonym_salt(salt: str | None) -> str:
    if salt is not None:
        return salt
    return os.environ.get("TRILENS_PSEUDONYM_SALT", "").strip() or "trilens-site"


_PSEUDONYM_HOST_RE = re.compile(r"^host-[0-9a-f]{8}$")


def pseudonymize_host_ip(host: str, salt: str | None = None) -> str:
    """Deterministic keyed SHA-256 display pseudonym (``host-<8hex>``); idempotent, zero impact on model scoring."""
    import hashlib

    if _PSEUDONYM_HOST_RE.fullmatch(host):
        return host
    eff_salt = _resolve_pseudonym_salt(salt)
    digest = hashlib.sha256(f"{eff_salt}:{host}".encode()).hexdigest()[:8]
    return f"host-{digest}"


def _pseudonymize_cidr(cidr: str, salt: str) -> str:
    import hashlib

    digest = hashlib.sha256(f"{salt}:net:{cidr}".encode()).hexdigest()[:8]
    return f"net-{digest}"


def _scrub_ips_in_text(
    text: str,
    salt: str,
    *,
    raw_host: str | None = None,
    preserve_cidrs: frozenset[str] = _DEFAULT_SAFE_CIDRS,
) -> str:
    """Scrub raw host IP and any observed IPv4/IPv6/CIDR tokens from display text while keeping static RFC1918 guidance."""
    out = text
    if raw_host:
        out = out.replace(raw_host, pseudonymize_host_ip(raw_host, salt=salt))

    def _scrub_token(tok: str) -> str:
        if tok in preserve_cidrs:
            return tok
        if "/" in tok:
            try:
                net = ipaddress.ip_network(tok, strict=False)
                if str(net) in preserve_cidrs:
                    return tok
                return _pseudonymize_cidr(str(net), salt)
            except ValueError:
                return tok
        try:
            addr = ipaddress.ip_address(tok)
            return pseudonymize_host_ip(str(addr), salt=salt)
        except ValueError:
            return tok

    def _repl(m: re.Match[str]) -> str:
        return _scrub_token(m.group(0))

    def _repl_v6(m: re.Match[str]) -> str:
        prefix = m.group("prefix") or ""
        ip_part = m.group("ip")
        if prefix:
            # Only merge `prefix` into the IPv6 address when it is a genuine 1..4-hex hextet (not `src:` or `host:`).
            head = prefix[:-1]
            if _HEX_HEXTET_RE.fullmatch(head):
                combined = prefix + ip_part
                scrubbed = _scrub_token(combined)
                if scrubbed != combined:
                    return scrubbed
            return prefix + _scrub_token(ip_part)
        return _scrub_token(ip_part)

    out = _IPV4_MAPPED_IPV6_RE.sub(_repl, out)
    out = _IPV4_OR_CIDR_RE.sub(_repl, out)
    out = _IPV6_OR_CIDR_RE.sub(_repl_v6, out)
    return out


def compute_capture_id(path: Path) -> str:
    """Compute a stable path-independent content digest (``cap-<12hex>``) for a Zeek file or directory."""
    if not path.exists():
        return ""
    h = hashlib.sha256()
    if path.is_file():
        files = [(path.name, path)]
    else:
        try:
            files = [
                (p.name, p)
                for p in sorted(path.iterdir(), key=lambda x: x.name)
                if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".labels.json")
            ]
        except OSError:
            return ""
    if not files:
        return ""
    for rel_name, fpath in files:
        try:
            size = fpath.stat().st_size
            h.update(f"{rel_name}:{size}:".encode())
            with fpath.open("rb") as fh:
                # Hash up to 1 MiB from head + 64 KiB from tail so large captures stay sub-millisecond & content-stable.
                head = fh.read(1_048_576)
                h.update(head)
                if size > 1_048_576:
                    fh.seek(max(0, size - 65_536))
                    h.update(fh.read(65_536))
        except OSError:
            continue
    return f"cap-{h.hexdigest()[:12]}"


def _sanitize_sensor_id(raw: str | None) -> str:
    """Strip control characters and bound ``sensor_id`` to <= 128 chars (prevents log-line injection)."""
    cleaned = _CTRL_CHARS.sub(" ", raw or "").strip().strip("/")
    cleaned = " ".join(cleaned.split())
    return cleaned[:128] or "default"


def resolve_sensor_id(
    path: Path,
    *,
    explicit_sensor_id: str | None = None,
    root: Path | None = None,
    display_label: str | None = None,
    multi_target: bool = False,
) -> str:
    """Resolve a stable logical ``sensor_id`` (explicit flag or relative namespace; never an absolute OS path)."""
    exp = _CTRL_CHARS.sub(" ", explicit_sensor_id or "").strip().strip("/")
    rel = ""
    if root is not None:
        try:
            r = path.relative_to(root).as_posix()
            if r and r != ".":
                rel = r
        except ValueError:
            rel = ""
    if exp:
        if multi_target:
            suffix = rel or (display_label or path.name)
            return _sanitize_sensor_id(f"{exp}/{suffix}" if suffix else exp)
        return _sanitize_sensor_id(exp)
    if rel:
        return _sanitize_sensor_id(rel)
    if display_label:
        return _sanitize_sensor_id(display_label)
    if multi_target:
        return _sanitize_sensor_id(path.name)
    return _sanitize_sensor_id((path.stem if path.is_file() else path.name) or "default")


def pseudonymize_verdict(v: Verdict, salt: str | None = None) -> Verdict:
    """Return a copy of ``v`` with display host IPs and embedded IP/CIDR strings pseudonymized without altering scores."""
    eff_salt = _resolve_pseudonym_salt(salt)
    raw_host = v.host
    if raw_host:
        pseudo = pseudonymize_host_ip(raw_host, salt=eff_salt)
        new_wid = (
            f"{pseudo}|{v.window_id.rsplit('|', 1)[1]}"
            if v.window_id and "|" in v.window_id and v.window_id.rsplit("|", 1)[0] == raw_host
            else (_scrub_ips_in_text(v.window_id, eff_salt, raw_host=raw_host) if v.window_id else None)
        )
    else:
        pseudo = None
        new_wid = _scrub_ips_in_text(v.window_id, eff_salt) if v.window_id else None

    new_ev = v.evidence
    if new_ev is not None:
        new_summary = (
            _scrub_ips_in_text(new_ev.summary, eff_salt, raw_host=raw_host)[:400]
            if new_ev.summary
            else new_ev.summary
        )
        new_cf = (
            _scrub_ips_in_text(new_ev.counterfactual_hint, eff_salt, raw_host=raw_host)[:300]
            if new_ev.counterfactual_hint
            else new_ev.counterfactual_hint
        )
        new_top = [_scrub_ips_in_text(s, eff_salt, raw_host=raw_host)[:512] for s in new_ev.top_strings]
        new_warns = [_scrub_ips_in_text(w, eff_salt, raw_host=raw_host) for w in new_ev.companion_warnings]
        new_ret = [
            item.model_copy(
                update={
                    "title": _scrub_ips_in_text(item.title, eff_salt, raw_host=raw_host),
                    "snippet": _scrub_ips_in_text(item.snippet, eff_salt, raw_host=raw_host)[:300],
                }
            )
            for item in new_ev.retrieved
        ]
        new_dissent = (
            _scrub_ips_in_text(new_ev.dissent_note, eff_salt, raw_host=raw_host)[:300]
            if new_ev.dissent_note
            else new_ev.dissent_note
        )
        new_ev = new_ev.model_copy(
            update={
                "summary": new_summary,
                "counterfactual_hint": new_cf,
                "dissent_note": new_dissent,
                "top_strings": new_top,
                "companion_warnings": new_warns,
                "retrieved": new_ret,
            }
        )
    new_detail = _scrub_ips_in_text(v.detail, eff_salt, raw_host=raw_host)[:500] if v.detail else v.detail
    new_rule_ev = (
        _scrub_ips_in_text(v.rule_evidence, eff_salt, raw_host=raw_host)[:256]
        if v.rule_evidence
        else v.rule_evidence
    )
    new_sensor_id = (
        _scrub_ips_in_text(v.sensor_id, eff_salt, raw_host=raw_host)[:128] if v.sensor_id else v.sensor_id
    )
    if (
        pseudo == v.host
        and new_wid == v.window_id
        and new_detail == v.detail
        and new_rule_ev == v.rule_evidence
        and new_sensor_id == v.sensor_id
        and new_ev == v.evidence
    ):
        return v
    return v.model_copy(
        update={
            "sensor_id": new_sensor_id,
            "host": pseudo,
            "window_id": new_wid,
            "detail": new_detail,
            "rule_evidence": new_rule_ev,
            "evidence": new_ev,
        }
    )


def _try_load_retriever(cfg: Config) -> EvidenceRetriever | None:
    """Load the offline frozen MiniLM ATT&CK v19.2 retriever when weights & index exist locally."""
    rc = cfg.retrieval
    if not (rc.model_dir / "model.safetensors").is_file() or not rc.index_file.is_file():
        return None
    fb_path = cfg.paths.outputs / "feedback" / "feedback.jsonl"
    try:
        return EvidenceRetriever(
            model_dir=rc.model_dir,
            index_file=rc.index_file,
            feedback_file=fb_path if fb_path.is_file() else None,
            max_length=rc.max_length,
        )
    except Exception as exc:
        logger.bind(error=f"{type(exc).__name__}: {exc}").warning(
            "failed to load evidence retriever; continuing without"
        )
        return None


# Control chars + Unicode Bidi override/isolate/directional (CVE-2021-42574 Trojan Source) & zero-width spoof chars.
_CTRL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]+")
_DISPLAY_STR_MAX = 256


def _clean_display_string(text: str, max_len: int = _DISPLAY_STR_MAX) -> str:
    """Sanitize control chars (NUL/CR/LF/etc.) and cap display length for Verdict.evidence.top_strings."""
    cleaned = _CTRL_CHARS.sub(" ", text).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _normalize_cidrs(items: list[str]) -> list[str]:
    """Validate and canonicalize CIDR strings (accepts hostbits via strict=False; raises ValueError on bad CIDR)."""
    out: list[str] = []
    for raw in items:
        try:
            net = ipaddress.ip_network(raw, strict=False)
        except ValueError as exc:
            raise ValueError(f"invalid CIDR {raw!r}: {exc}") from exc
        out.append(str(net))
    return out


def parse_local_nets(local_nets: str | list[str] | None, fallback: list[str]) -> list[str]:
    """Parse and validate an optional comma/whitespace-separated CIDR list, falling back to ``fallback``."""
    if local_nets is None:
        return _normalize_cidrs(list(fallback))
    if isinstance(local_nets, list):
        cleaned = [x.strip() for x in local_nets if x.strip()]
        return _normalize_cidrs(cleaned) if cleaned else _normalize_cidrs(list(fallback))
    cleaned = [x.strip() for x in local_nets.replace(";", ",").split(",") if x.strip()]
    return _normalize_cidrs(cleaned) if cleaned else _normalize_cidrs(list(fallback))


def _cidr_membership_flags(ips: pl.Series, networks: list[str]) -> list[bool]:
    """Compute per-row CIDR membership flags for IP strings against canonical networks."""
    nets = [ipaddress.ip_network(n, strict=False) for n in networks]
    cache: dict[str, bool] = {}
    out: list[bool] = []
    for raw in ips.to_list():
        if not raw:
            out.append(False)
            continue
        hit = cache.get(raw)
        if hit is None:
            try:
                addr = ipaddress.ip_address(raw)
                mapped = addr.ipv4_mapped if isinstance(addr, ipaddress.IPv6Address) else None
                hit = any(
                    (addr.version == net.version and addr in net)
                    or (mapped is not None and net.version == 4 and mapped in net)
                    for net in nets
                )
            except ValueError:
                hit = False
            cache[raw] = hit
        out.append(hit)
    return out


def _resolve_local_originators(
    rows: pl.DataFrame,
    networks: list[str],
    *,
    force_local_nets: bool = False,
    source: str = "",
    pseudonymize_ips: bool = False,
    pseudonym_salt: str | None = None,
) -> tuple[list[str], pl.DataFrame]:
    """Resolve local originators and align ``local_orig``/``local_resp`` when CIDR override/fallback applies.

    - Explicit ``--local-nets`` (``force_local_nets=True``) ALWAYS overrides Zeek's ``local_orig``/``local_resp``
      (fixing stock ``zeek -r file.pcap`` captures where Zeek emits ``local_orig=F`` on every row).
    - Without explicit ``--local-nets``, respects non-null ``local_orig``; if every row has ``local_orig=False``
      while default RFC 1918/ULA CIDRs match originators, falls back to CIDR membership with a warning.
    """
    if rows.height == 0:
        return [], rows
    norm_nets = _normalize_cidrs(networks)
    cidr_local = sorted(set(local_hosts(rows["orig_h"], norm_nets)))

    def _apply_cidr_flags(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            pl.Series("local_orig", _cidr_membership_flags(df["orig_h"], norm_nets), dtype=pl.Boolean),
            pl.Series("local_resp", _cidr_membership_flags(df["resp_h"], norm_nets), dtype=pl.Boolean),
        )

    if force_local_nets:
        return cidr_local, _apply_cidr_flags(rows)
    if "local_orig" not in rows.columns or rows["local_orig"].null_count() == rows.height:
        return cidr_local, rows
    explicit_true = set(rows.filter(pl.col("local_orig") == True)["orig_h"].drop_nulls().unique().to_list())  # noqa: E712
    null_hosts = rows.filter(pl.col("local_orig").is_null())["orig_h"]
    fallback_local = set(local_hosts(null_hosts, norm_nets)) if null_hosts.len() else set()
    resolved = sorted(explicit_true | fallback_local)
    if not resolved and cidr_local:
        log_source = source
        log_nets = norm_nets
        if pseudonymize_ips:
            eff_salt = _resolve_pseudonym_salt(pseudonym_salt)
            log_source = _scrub_ips_in_text(source, eff_salt)
            log_nets = [_scrub_ips_in_text(n, eff_salt) for n in norm_nets]
        logger.bind(source=log_source, matched_hosts=len(cidr_local), networks=log_nets).warning(
            "all rows had local_orig=False (stock zeek -r capture); falling back to CIDR local_networks"
        )
        return cidr_local, _apply_cidr_flags(rows)
    return resolved, rows


def contract_rejects(rows: pl.DataFrame, source: str) -> tuple[pl.DataFrame, dict[str, int]]:
    """Check every row against the strict ConnRecord contract; drop and count violations, never raise."""
    bad: dict[int, str] = {}
    for off in range(
        0, rows.height, 20_000
    ):  # in slices: one call holds every row's dict and ConnRecord at once
        try:
            RECORDS.validate_python(rows.slice(off, 20_000).to_dicts())
        except ValidationError as e:
            for err in e.errors():  # loc = (row index in the slice, field, ...)
                bad.setdefault(off + int(err["loc"][0]), f"contract_{err['loc'][1]}")
    if not bad:
        return rows, {}
    counts = dict(Counter(bad.values()))
    logger.bind(source=source).warning(
        "rows rejected by the ConnRecord contract", rejects=counts, kept=rows.height - len(bad)
    )
    return rows.filter(~pl.int_range(pl.len()).is_in(list(bad))), counts


_LOW_LOCAL_COVERAGE_WARN = 0.25


def compute_local_host_coverage(rows: pl.DataFrame, local_originators: list[str]) -> float:
    """Return the fraction of valid ``conn`` rows whose originator matched local hosts / ``--local-nets``."""
    if rows.height == 0 or not local_originators:
        return 0.0
    matched = int(rows.filter(pl.col("orig_h").is_in(local_originators)).height)
    return float(np.clip(matched / rows.height, 0.0, 1.0))


def _suggest_cidr_hint(ips: pl.Series) -> str | None:
    """Suggest a compact representative CIDR (``/16`` for IPv4, ``/48`` for IPv6) from observed originators."""
    counts = Counter(str(x) for x in ips.drop_nulls().to_list() if x)
    for raw, _ in counts.most_common(5):
        try:
            addr = ipaddress.ip_address(raw)
        except ValueError:
            continue
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        if addr.is_loopback or addr.is_multicast or addr.is_unspecified:
            continue
        prefix = 16 if addr.version == 4 else 48
        return str(ipaddress.ip_network(f"{addr}/{prefix}", strict=False))
    return None


def _effective_local_nets(local_nets: str | list[str] | None) -> tuple[str | list[str] | None, bool]:
    """Resolve explicit ``local_nets`` or ``LOCAL_NETS`` environment fallback and whether an override is active."""
    if local_nets is not None:
        if isinstance(local_nets, list):
            cleaned = [x.strip() for x in local_nets if x.strip()]
            if cleaned:
                return cleaned, True
        elif local_nets.strip():
            return local_nets.strip(), True
    env_nets = os.environ.get("LOCAL_NETS", "").strip()
    if env_nets:
        return env_nets, True
    return None, False


def _confidence(
    p: np.ndarray,
    verdict: str,
    family: int,
    *,
    reason: str = "",
    disagreement_score: float = 0.0,
    ood_norm: float = 0.0,
) -> float:
    """Backward-compatible scalar certainty in the emitted verdict (see also :func:`_separated_confidence`).

    - ``normal`` -> ``P_fused(normal)``
    - ``malicious`` -> ``1.0`` on deterministic Tier-0 rule hit, else ``P_fused(family)`` (or ``1 - P_fused(normal)``)
    - ``anomalous`` -> ``max(1 - P_fused(normal), disagreement_score, ood_norm)`` in ``[0, 1]``
    """
    p_norm = float(np.clip(p[0], 0.0, 1.0))
    if verdict == "normal":
        if reason == "tier0_rule":
            return 1.0
        return p_norm
    if verdict == "malicious":
        if reason == "tier0_rule":
            return 1.0
        return float(np.clip(p[family], 0.0, 1.0)) if family >= 0 else float(np.clip(1.0 - p_norm, 0.0, 1.0))
    # anomalous escalation: report certainty in the escalation itself, never P(normal)
    return float(np.clip(max(1.0 - p_norm, float(disagreement_score), float(ood_norm)), 0.0, 1.0))


def _separated_confidence(
    p: np.ndarray,
    verdict: str,
    family_idx: int,
    *,
    reason: str = "",
    family_name: str | None = None,
    tactic: str | None = None,
    tier0_rule_ids: list[str] | None = None,
    disagreement_score: float = 0.0,
    ood_norm: float = 0.0,
) -> tuple[float | None, float | None, str | None]:
    """Return strictly separated ``(class_probability, review_priority, rule_evidence)`` semantics.

    - Closed-world probabilistic verdicts (``normal``, neural ``malicious``): calibrated
      ``class_probability = P_fused(predicted_class)`` (governed by classifier ECE).
    - Deterministic Tier-0 rule verdicts (``reason == 'tier0_rule'``): ``rule_evidence`` provenance string
      explicitly labeled as a deterministic signature/allowlist match (not probabilistic confidence).
    - Open-world ``anomalous`` deferrals: ``review_priority`` in ``[0, 1]`` explicitly treated as a triage
      urgency score (not a calibrated probability).
    """
    p_norm = float(np.clip(p[0], 0.0, 1.0))
    if verdict == "normal":
        if reason == "tier1_filtered":
            # Tier-1 fast-exit skipped Stage-2 neural models; never present Tier-1 MLP score as calibrated P_fused.
            return None, None, None
        if reason == "tier0_rule":
            ids_txt = ", ".join(tier0_rule_ids) if tier0_rule_ids else "tier0_rule"
            ev = f"{ids_txt} — deterministic host allowlist rule (not probabilistic confidence)"
            return None, None, ev[:256]
        return round(p_norm, 4), None, None
    if verdict == "malicious":
        if reason == "tier0_rule":
            ids_txt = ", ".join(tier0_rule_ids) if tier0_rule_ids else "tier0_rule"
            ctx = "; ".join(x for x in (family_name, tactic) if x)
            suffix = f" ({ctx})" if ctx else ""
            ev = f"{ids_txt}{suffix} — deterministic signature match (not probabilistic confidence)"
            return None, None, ev[:256]
        prob = (
            float(np.clip(p[family_idx], 0.0, 1.0))
            if family_idx >= 0
            else float(np.clip(1.0 - p_norm, 0.0, 1.0))
        )
        return round(prob, 4), None, None
    prio = float(np.clip(max(1.0 - p_norm, float(disagreement_score), float(ood_norm)), 0.0, 1.0))
    return None, round(prio, 4), None


def _energy_score(logits_row: np.ndarray, temperature: float = 1.0) -> float:
    """Free-energy OOD score ``-T * logsumexp(z / T)``."""
    scaled = logits_row.astype(np.float64) / max(float(temperature), 1e-6)
    m = float(np.max(scaled))
    return float(-temperature * (m + np.log(np.sum(np.exp(scaled - m)))))


def _normalised_prob_dict(names: list[str], probs_row: np.ndarray) -> dict[str, float]:
    """Round probabilities to 4 decimals ensuring exact sum within Pydantic's +-0.01 invariant."""
    vals = np.clip(np.asarray(probs_row, dtype=np.float64), 0.0, 1.0)
    total = float(vals.sum())
    vals = vals / total if total > 0 else np.full(len(names), 1.0 / len(names))
    rounded = [round(float(x), 4) for x in vals]
    diff = round(1.0 - sum(rounded), 4)
    if rounded and abs(diff) > 0:
        idx = int(np.argmax(rounded))
        rounded[idx] = round(float(np.clip(rounded[idx] + diff, 0.0, 1.0)), 4)
    return dict(zip(names, rounded, strict=True))


def _binary_jsd_norm(p: float, q: float) -> float:
    """Jensen-Shannon divergence between Bern(p) and Bern(q), normalized to [0, 1]."""
    p = float(np.clip(p, 1e-7, 1.0 - 1e-7))
    q = float(np.clip(q, 1e-7, 1.0 - 1e-7))
    m = 0.5 * (p + q)
    kl_pm = p * np.log(p / m) + (1.0 - p) * np.log((1.0 - p) / (1.0 - m))
    kl_qm = q * np.log(q / m) + (1.0 - q) * np.log((1.0 - q) / (1.0 - m))
    return float(np.clip(0.5 * (kl_pm + kl_qm) / np.log(2.0), 0.0, 1.0))


def _assess_with_stats(
    path: Path,
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    prov: Provenance,
    *,
    local_networks: list[str] | None = None,
    force_local_nets: bool | None = None,
    retriever: EvidenceRetriever | _LazyRetriever | None = None,
    display_label: str | None = None,
    disable_text: bool = False,
    sensor_id: str = "default",
    capture_id: str | None = None,
    policy: PolicyName = "full",
    pseudonymize_ips: bool = False,
    pseudonym_salt: str | None = None,
    _apply_pseudonym: bool = True,
) -> tuple[list[Verdict], float | None, str | None]:
    """Assess one Zeek log directory or conn file and return ``(verdicts, local_host_coverage, local_net_warning)``."""
    explicit_override = (local_networks is not None) if force_local_nets is None else force_local_nets
    label = display_label or path.name
    norm_sensor = _sanitize_sensor_id(sensor_id)
    cap_id = capture_id if capture_id is not None else compute_capture_id(path)
    read_warnings: list[str] = []
    eff_salt = _resolve_pseudonym_salt(pseudonym_salt) if pseudonymize_ips else ""
    try:
        verdicts, coverage, warn = _assess_rows_with_stats(
            read_zeek(path, cfg.pipeline.max_input_bytes, warnings_out=read_warnings),
            path,
            cfg,
            scorer,
            th,
            prov,
            local_networks=local_networks,
            force_local_nets=explicit_override,
            retriever=retriever,
            companion_warnings=read_warnings,
            display_label=label,
            disable_text=disable_text,
            sensor_id=norm_sensor,
            capture_id=cap_id,
            policy=policy,
            pseudonymize_ips=pseudonymize_ips,
            pseudonym_salt=pseudonym_salt,
        )
        if pseudonymize_ips and _apply_pseudonym:
            verdicts = [pseudonymize_verdict(v, salt=eff_salt) for v in verdicts]
        return verdicts, coverage, warn
    except InputError as e:
        if display_label and display_label != path.name:
            detail = f"{label}: {e.detail}"
        else:
            detail = e.detail if (label and label in e.detail) else f"{label}: {e.detail}"
        ca = cannot_assess(e.reason, detail, prov, sensor_id=norm_sensor, capture_id=cap_id)
        if pseudonymize_ips and _apply_pseudonym:
            ca = pseudonymize_verdict(ca, salt=eff_salt)
        return [ca], None, None
    except (
        Exception
    ) as e:  # parser gap, or a failure in windows, features or scoring: still a structured answer
        log_lbl = _scrub_ips_in_text(label, eff_salt) if pseudonymize_ips else label
        logger.bind(input=log_lbl).exception("unexpected failure assessing input")
        exc_msg = f"{type(e).__name__}: {e}"
        if display_label and display_label != path.name:
            exc_msg = f"{label}: {exc_msg}"
        ca = cannot_assess("internal_error", exc_msg, prov, sensor_id=norm_sensor, capture_id=cap_id)
        if pseudonymize_ips and _apply_pseudonym:
            ca = pseudonymize_verdict(ca, salt=eff_salt)
        return [ca], None, None


_MIN_DEGRADED_GATE_ROWS = 10


_ZEEK_UNSET_UPPER = frozenset({"", "-", "(EMPTY)"})


def _check_degraded_telemetry(rows: pl.DataFrame) -> str | None:
    """Detect R5-style catastrophic field corruption (100% unset service, OTH/unset state, missing/zero bytes).

    Returns a plain-English diagnostic string when ``rows`` fails the telemetry sanity gate, else ``None``.
    Never rejects sparse captures (<10 rows), legitimate S0/REJ port scans whose ``conn_state`` is intact,
    or pure-ICMP ping captures (where Zeek natively emits unset service, ``OTH`` state, and zero L4 bytes).
    Safely handles Polars ``pl.Null`` columns, literal Zeek unset tokens (``"-"``/``"(empty)"``), and float ``NaN``.
    """
    if rows.height < _MIN_DEGRADED_GATE_ROWS:
        return None
    if "proto" in rows.columns and rows.schema["proto"] != pl.Null:
        non_icmp = rows.filter(
            pl.col("proto").cast(pl.String, strict=False).str.to_lowercase().fill_null("") != "icmp"
        )
        if non_icmp.height < _MIN_DEGRADED_GATE_ROWS:
            return None
        rows = non_icmp

    def _str_col_all_in(col: str, allowed_upper: frozenset[str]) -> bool:
        if col not in rows.columns or rows.schema[col] == pl.Null:
            return True
        norm = pl.col(col).cast(pl.String, strict=False).str.strip_chars().str.to_uppercase()
        non_allowed = rows.filter(norm.is_not_null() & ~norm.is_in(list(allowed_upper))).height
        return int(non_allowed) == 0

    svc_unset = _str_col_all_in("service", _ZEEK_UNSET_UPPER)
    if not svc_unset:
        return None
    state_degraded = _str_col_all_in("conn_state", _ZEEK_UNSET_UPPER | {"OTH"})
    if not state_degraded:
        return None

    def _valid_numeric(col: str) -> pl.Series:
        if col not in rows.columns or rows.schema[col] == pl.Null:
            return pl.Series(col, [], dtype=pl.Float64)
        s = rows[col].cast(pl.Float64, strict=False).drop_nulls()
        return s.filter(~s.is_nan())

    def _all_null(col: str) -> bool:
        return _valid_numeric(col).len() == 0

    def _all_null_or_zero(col: str) -> bool:
        s = _valid_numeric(col)
        return s.len() == 0 or int((s != 0.0).sum() or 0) == 0

    bytes_all_null = _all_null("orig_bytes") and _all_null("resp_bytes")
    all_zero_const = (
        _all_null_or_zero("orig_bytes") and _all_null_or_zero("resp_bytes") and _all_null_or_zero("duration")
    )
    if bytes_all_null or all_zero_const:
        mode = "all-null byte fields" if bytes_all_null else "all-zero byte and duration fields"
        return (
            f"degraded telemetry ({rows.height} conn rows have 100% unset service, OTH/unset conn_state, "
            f"and {mode}); verify Zeek conn.log field extraction before triaging"
        )
    return None


def _dissent_note(verdict: str, per_view: PerViewScores, normal_name: str) -> str | None:
    """Name each view that scored a normal-verdict window above 0.5 malicious (display only; changes no verdict)."""
    if verdict != "normal":
        return None
    scores = {
        "connection": None if per_view.conn_probs is None else 1.0 - per_view.conn_probs[normal_name],
        "strings": per_view.text_malicious_prob,
        "image": None if per_view.image_probs is None else 1.0 - per_view.image_probs[normal_name],
    }
    high = [f"{name} view {p:.2f}" for name, p in scores.items() if p is not None and p > 0.5]
    if not high:
        return None
    return f"Verdict is normal, but malicious probability was {', '.join(high)}. Review if this host matters."


def assess(
    path: Path,
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    prov: Provenance,
    *,
    local_networks: list[str] | None = None,
    force_local_nets: bool | None = None,
    retriever: EvidenceRetriever | _LazyRetriever | None = None,
    display_label: str | None = None,
    disable_text: bool = False,
    sensor_id: str = "default",
    capture_id: str | None = None,
    policy: PolicyName = "full",
    pseudonymize_ips: bool = False,
    pseudonym_salt: str | None = None,
) -> list[Verdict]:
    """Verdicts for one Zeek log directory or conn log file; a failure anywhere is a structured verdict."""
    verdicts, _, _ = _assess_with_stats(
        path,
        cfg,
        scorer,
        th,
        prov,
        local_networks=local_networks,
        force_local_nets=force_local_nets,
        retriever=retriever,
        display_label=display_label,
        disable_text=disable_text,
        sensor_id=sensor_id,
        capture_id=capture_id,
        policy=policy,
        pseudonymize_ips=pseudonymize_ips,
        pseudonym_salt=pseudonym_salt,
    )
    return verdicts


assess_zeek = assess  # descriptive alias for single-capture Zeek assessment


def _assess_rows(
    raw: pl.DataFrame,
    path: Path,
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    prov: Provenance,
    *,
    local_networks: list[str] | None = None,
    force_local_nets: bool = False,
    retriever: EvidenceRetriever | None = None,
    disable_text: bool = False,
    sensor_id: str = "default",
    capture_id: str = "",
    policy: PolicyName = "full",
    pseudonymize_ips: bool = False,
    pseudonym_salt: str | None = None,
) -> list[Verdict]:
    """Verdicts for parsed rows (backward-compatible wrapper around :func:`_assess_rows_with_stats`)."""
    verdicts, _, _ = _assess_rows_with_stats(
        raw,
        path,
        cfg,
        scorer,
        th,
        prov,
        local_networks=local_networks,
        force_local_nets=force_local_nets,
        retriever=retriever,
        disable_text=disable_text,
        sensor_id=sensor_id,
        capture_id=capture_id,
        policy=policy,
        pseudonymize_ips=pseudonymize_ips,
        pseudonym_salt=pseudonym_salt,
    )
    return verdicts


def _assess_rows_with_stats(
    raw: pl.DataFrame,
    path: Path,
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    prov: Provenance,
    *,
    local_networks: list[str] | None = None,
    force_local_nets: bool = False,
    retriever: EvidenceRetriever | _LazyRetriever | None = None,
    companion_warnings: list[str] | None = None,
    display_label: str | None = None,
    disable_text: bool = False,
    sensor_id: str = "default",
    capture_id: str = "",
    policy: PolicyName = "full",
    pseudonymize_ips: bool = False,
    pseudonym_salt: str | None = None,
) -> tuple[list[Verdict], float | None, str | None]:
    """Verdicts + local-network coverage diagnostics for parsed rows."""
    label = display_label or path.name
    norm_sensor = _sanitize_sensor_id(sensor_id)
    eff_salt = _resolve_pseudonym_salt(pseudonym_salt) if pseudonymize_ips else ""
    log_label = _scrub_ips_in_text(label, eff_salt) if pseudonymize_ips else label
    nets = _normalize_cidrs(local_networks if local_networks is not None else cfg.data.local_networks)
    data_cfg = cfg.data.model_copy(update={"local_networks": nets})
    rows, rejects = split_rejects(raw, log_label)
    rows, contract = contract_rejects(rows, log_label)
    rejects |= contract
    if rows.height == 0:
        return (
            [
                cannot_assess(
                    "no_valid_records",
                    f"{label}: all {raw.height} records failed validation: {rejects}",
                    prov,
                    sensor_id=norm_sensor,
                    capture_id=capture_id,
                )
            ],
            None,
            None,
        )
    degraded_msg = _check_degraded_telemetry(rows)
    if degraded_msg is not None:
        logger.bind(input=log_label, valid_rows=rows.height, reason="degraded_input").warning(degraded_msg)
        return (
            [
                cannot_assess(
                    "degraded_input",
                    f"{label}: {degraded_msg}",
                    prov,
                    sensor_id=norm_sensor,
                    capture_id=capture_id,
                )
            ],
            None,
            None,
        )
    local, rows = _resolve_local_originators(
        rows,
        nets,
        force_local_nets=force_local_nets,
        source=label,
        pseudonymize_ips=pseudonymize_ips,
        pseudonym_salt=pseudonym_salt,
    )
    coverage = round(compute_local_host_coverage(rows, local), 4)
    local_net_warning: str | None = None
    if not local:
        cidr_hint = _suggest_cidr_hint(rows["orig_h"])
        hint_txt = f" (observed e.g. {cidr_hint})" if cidr_hint else ""
        local_net_warning = (
            f"0% local host coverage — pass --local-nets <CIDR> or LOCAL_NETS=<CIDR>{hint_txt}"
        )
        detail = (
            f"{label}: {local_net_warning}; 0/{rows.height} valid conn rows matched local_orig=True or {nets}"
        )
        log_warn = _scrub_ips_in_text(local_net_warning, eff_salt) if pseudonymize_ips else local_net_warning
        log_nets = [_scrub_ips_in_text(n, eff_salt) for n in nets] if pseudonymize_ips else nets
        logger.bind(input=log_label, valid_rows=rows.height, local_networks=log_nets, coverage=0.0).warning(
            log_warn
        )
        return (
            [cannot_assess("no_local_hosts", detail, prov, sensor_id=norm_sensor, capture_id=capture_id)],
            0.0,
            (log_warn if pseudonymize_ips else local_net_warning),
        )
    if coverage < _LOW_LOCAL_COVERAGE_WARN:
        matched_n = int(rows.filter(pl.col("orig_h").is_in(local)).height)
        non_local_ips = rows.filter(~pl.col("orig_h").is_in(local))["orig_h"]
        cidr_hint = _suggest_cidr_hint(non_local_ips)
        hint_txt = f" (e.g. --local-nets {cidr_hint})" if cidr_hint else ""
        local_net_warning = (
            f"Low local host coverage ({coverage:.1%}: {matched_n}/{rows.height} valid conn rows); "
            f"pass --local-nets <CIDR> or LOCAL_NETS=<CIDR>{hint_txt} if internal subnets are missing"
        )
        log_warn = _scrub_ips_in_text(local_net_warning, eff_salt) if pseudonymize_ips else local_net_warning
        logger.bind(
            input=log_label, coverage=coverage, matched_rows=matched_n, total_rows=rows.height
        ).warning(log_warn)
        if pseudonymize_ips:
            local_net_warning = log_warn

    # Build windows (and full raw-event 2D Traffic Images BEFORE sample_events() when available!)
    img_batch = None
    if hasattr(win_mod, "build_windows_with_images"):
        bw_fn = win_mod.build_windows_with_images
        if "force_local_nets" in inspect.signature(bw_fn).parameters:
            meta, events, img_batch = bw_fn(rows, data_cfg, local, force_local_nets=force_local_nets)
        else:
            meta, events, img_batch = bw_fn(rows, data_cfg, local)
    else:
        bw_fn = win_mod.build_windows
        if "force_local_nets" in inspect.signature(bw_fn).parameters:
            meta, events = bw_fn(rows, data_cfg, local, force_local_nets=force_local_nets)
        else:
            meta, events = bw_fn(rows, data_cfg, local)

    small = meta["n_events"] < cfg.pipeline.min_events_to_assess
    out = [
        cannot_assess(
            "too_few_events",
            f"{n} events < {cfg.pipeline.min_events_to_assess}",
            prov,
            wid,
            host,
            sensor_id=norm_sensor,
            capture_id=capture_id,
        )
        for wid, host, n in meta.filter(small).select("window_id", "orig_h", "n_events").iter_rows()
    ]
    meta = meta.filter(~small)
    if meta.height == 0:
        return out, coverage, local_net_warning
    events = events.filter(pl.col("window_id").is_in(meta["window_id"].implode())).sort("window_id", "pos")

    ws_kwargs: dict[str, Any] = {}
    if img_batch is not None:
        keep_ids = set(meta["window_id"].to_list())
        idx_map = {wid: idx for idx, wid in enumerate(img_batch.window_ids) if wid in keep_ids}
        sel = [idx_map[wid] for wid in meta["window_id"].to_list() if wid in idx_map]
        if len(sel) == meta.height:
            ws_kwargs["rasters"] = img_batch.rasters[sel]
            ws_kwargs["series"] = img_batch.series[sel]
            ws_kwargs["periodicity_peak"] = img_batch.periodicity_peak[sel]
    try:
        ws = window_set(meta, events, nets, np.zeros(meta.height, dtype=np.int64), **ws_kwargs)
    except TypeError:
        ws = window_set(meta, events, nets, np.zeros(meta.height, dtype=np.int64))

    names, w = classes(cfg), cfg.data.window_seconds
    n_win = meta.height
    eff_disable_text = bool(disable_text or policy == "conn_only")
    if policy == "conn_only" and th is not None and th.provenance.get("policy") != "conn_only":
        th = load_conn_only_thresholds(cfg, base_th=th)
    ruleset = getattr(scorer, "rules", None) or load_rules()
    raw_strings = [list(s or []) for s in meta["strings"].to_list()]
    filtered_strings: list[list[str]] = []
    allow_ids_per_win: list[list[str]] = []
    for ss in raw_strings:
        kept, trig = filter_allowlisted_strings(ruleset, ss)
        filtered_strings.append(kept)
        allow_ids_per_win.append(trig)

    # Support full tri-view or conn_only scorer if available, else cleanly use Stage-1 conn + text scorer
    score_origin_arr: np.ndarray | None = None
    routing_reason_arr: np.ndarray | None = None
    tier2_skipped_arr: np.ndarray | None = None
    win_timing_ms = np.zeros(n_win, dtype=np.float64)

    if hasattr(scorer, "score_windows"):
        benign_cache = _load_benign_string_cache(cfg)
        sw_params = inspect.signature(scorer.score_windows).parameters
        sw_kwargs: dict[str, Any] = {
            "filtered_strings": (
                [[] for _ in raw_strings]
                if (eff_disable_text and "use_text" not in sw_params)
                else filtered_strings
            )
        }
        if "benign_string_cache" in sw_params:
            sw_kwargs["benign_string_cache"] = benign_cache if benign_cache else None
        if "use_text" in sw_params:
            sw_kwargs["use_text"] = not eff_disable_text
        if "policy" in sw_params and policy != "full":
            sw_kwargs["policy"] = policy
        elif policy == "conn_only":
            if "use_image" in sw_params:
                sw_kwargs["use_image"] = False
            if "use_tier1" in sw_params:
                sw_kwargs["use_tier1"] = False
            if "use_disagreement" in sw_params:
                sw_kwargs["use_disagreement"] = False
        if "per_window_timing" in sw_params:
            sw_kwargs["per_window_timing"] = True

        t0_inf = time.perf_counter()
        scored = scorer.score_windows(ws, th, **sw_kwargs)
        elapsed_inf_ms = (time.perf_counter() - t0_inf) * 1000.0
        fused_probs = scored["fused_probs"]
        conn_probs = scored["conn_probs"]
        image_probs = scored.get("image_probs")
        s_score = np.full(n_win, np.nan, dtype=np.float64) if eff_disable_text else scored["string_scores"]
        rules = scored["rules"]
        verdict = scored["verdict"]
        reason = scored["reason"]
        family_idx = scored["family_idx"]
        ood_knn = scored["ood_knn"]
        ood_energy = scored["ood_energy"]
        tier_reached = scored["tier_reached"]
        d_traffic = scored["disagreement_traffic"]
        d_text = np.full(n_win, np.nan, dtype=np.float64) if eff_disable_text else scored["disagreement_text"]
        d_score = scored["disagreement_score"]
        dissenting = scored["dissenting_view"]
        score_origin_arr = scored.get("score_origin")
        routing_reason_arr = scored.get("routing_reason")
        tier2_skipped_arr = scored.get("tier2_skipped")
        if "timing_ms" in scored and scored["timing_ms"] is not None:
            win_timing_ms = np.asarray(scored["timing_ms"], dtype=np.float64)
        else:
            win_timing_ms = np.full(n_win, elapsed_inf_ms / max(n_win, 1), dtype=np.float64)
        has_image = image_probs is not None
        lambda_ood = getattr(th, "lambda_ood", None)
    else:
        t0_inf = time.perf_counter()
        logits = scorer.conn_logits(ws)
        fused_probs = softmax(logits, th.temperature)
        conn_probs = fused_probs
        image_probs = None
        has_image = img_batch is not None and policy != "conn_only"
        s_score = (
            np.full(n_win, np.nan, dtype=np.float64)
            if eff_disable_text
            else scorer.string_scores(filtered_strings)
        )
        rules = scorer.rule_hits(ws)
        verdict, reason, family_idx = decide(fused_probs, s_score, rules, th.theta, th.tau_m, th.tau_s)
        elapsed_inf_ms = (time.perf_counter() - t0_inf) * 1000.0
        win_timing_ms = np.full(n_win, elapsed_inf_ms / max(n_win, 1), dtype=np.float64)
        ood_knn = np.zeros(n_win, dtype=np.float64)
        ood_energy = np.array(
            [_energy_score(logits[i], th.temperature) for i in range(n_win)], dtype=np.float64
        )
        tier_reached = np.array([0 if h else 2 for h in rules], dtype=np.int64)
        d_traffic = np.zeros(n_win, dtype=np.float64)
        d_text = np.array(
            [
                np.nan
                if np.isnan(s_score[i])
                else _binary_jsd_norm(float(s_score[i]), float(1.0 - conn_probs[i, 0]))
                for i in range(n_win)
            ],
            dtype=np.float64,
        )
        d_score = np.array(
            [0.0 if np.isnan(d_text[i]) else float(d_text[i]) for i in range(n_win)], dtype=np.float64
        )
        dissenting = np.array(
            ["strings" if str(reason[i]) == "views_disagree" else None for i in range(n_win)], dtype=object
        )
        lambda_ood = getattr(th, "lambda_ood", None)

    rule_by_id = {r.id: r for r in ruleset.rules}
    cache = getattr(scorer, "cache", {})
    periodicity_col = (
        meta["periodicity_peak"].to_list() if "periodicity_peak" in meta.columns else [0.0] * n_win
    )
    dom_svc_col = meta["dominant_service"].to_list() if "dominant_service" in meta.columns else [None] * n_win
    top_port_col = meta["top_resp_p"].to_list() if "top_resp_p" in meta.columns else [None] * n_win

    for i, row in enumerate(meta.iter_rows(named=True)):
        v, r = str(verdict[i]), str(reason[i])
        parsed_hits = [parse_rule_hit(h) for h in rules[i]]
        rule_ids = [rid for rid, _, _ in parsed_hits]
        if allow_ids_per_win[i]:
            rule_ids = list(dict.fromkeys([*rule_ids, *allow_ids_per_win[i]]))

        fam_i = int(family_idx[i])
        family = (names[fam_i] if fam_i >= 0 else None) if v != "normal" else None
        if v != "normal" and family is None and r == "tier0_rule" and parsed_hits:
            rid0, _, hint0 = parsed_hits[0]
            family = hint0 or (rule_by_id[rid0].family_hint if rid0 in rule_by_id else None)
            if family in names:
                fam_i = names.index(family)
        tactic = (
            None
            if v == "normal"
            else (
                TACTIC.get(family)
                if family
                else (
                    rule_by_id[parsed_hits[0][0]].tactic
                    if parsed_hits and parsed_hits[0][0] in rule_by_id
                    else None
                )
            )
        )

        is_t1_skip = bool(
            r == "tier1_filtered" or (tier2_skipped_arr is not None and bool(tier2_skipped_arr[i]))
        )
        if score_origin_arr is not None and score_origin_arr[i]:
            score_origin_i: ScoreOrigin = str(score_origin_arr[i])  # type: ignore[assignment]
        elif r == "tier0_rule":
            score_origin_i = "tier0_rule"
        elif is_t1_skip:
            score_origin_i = "tier1_screen"
        elif v == "anomalous":
            score_origin_i = "abstention"
        else:
            score_origin_i = "tier2_neural"

        if routing_reason_arr is not None and routing_reason_arr[i]:
            routing_reason_i = str(routing_reason_arr[i])
        elif r == "tier0_rule":
            routing_reason_i = "tier0_deterministic_rule"
        elif is_t1_skip:
            routing_reason_i = "tier1_routine_fast_exit"
        elif policy == "conn_only":
            routing_reason_i = "tier2_conn_only_policy"
        elif v == "anomalous":
            routing_reason_i = f"tier2_abstention_{r}"
        else:
            routing_reason_i = "tier2_full_neural"

        str_list = [] if (eff_disable_text or is_t1_skip) else filtered_strings[i]
        ranked = [
            _clean_display_string(s) for s in sorted(str_list, key=lambda s: -float(cache.get(s, 0.0)))[:5]
        ]
        s_val = None if (is_t1_skip or np.isnan(s_score[i])) else float(np.clip(s_score[i], 0.0, 1.0))
        d_tr_i = 0.0 if is_t1_skip else float(np.clip(d_traffic[i], 0.0, 1.0))
        d_tx_i = (
            None
            if (is_t1_skip or d_text[i] is None or np.isnan(d_text[i]))
            else float(np.clip(d_text[i], 0.0, 1.0))
        )
        d_sc_i = 0.0 if is_t1_skip else float(np.clip(d_score[i], 0.0, 1.0))
        diss_i = None if is_t1_skip else (str(dissenting[i]) if dissenting[i] is not None else None)
        ood_d_i = 0.0 if is_t1_skip else max(0.0, float(ood_knn[i]))
        if lambda_ood is not None and r == "ood_knn":
            lam = max(float(lambda_ood), 1e-6)
            raw_urg = (
                0.5 + 0.5 * (1.0 - float(np.exp(-max(ood_d_i - lam, 0.0) / lam)))
                if ood_d_i >= lam
                else 0.5 * (ood_d_i / lam)
            )
            ood_norm = float(np.clip(raw_urg, 0.0, 0.9999))
        else:
            ood_norm = 0.0
        likely_fam: str | None = None
        likely_fam_prob: float | None = None
        if v == "anomalous" and len(names) > 1:
            atk_probs = fused_probs[i, 1:]
            best_atk = int(np.argmax(atk_probs)) + 1
            best_p = float(fused_probs[i, best_atk])
            if best_p >= 0.50:
                likely_fam = names[best_atk]
                likely_fam_prob = round(float(np.clip(best_p, 0.0, 1.0)), 4)
        warn_list = list(companion_warnings[:16]) if companion_warnings else []
        tier_i = int(tier_reached[i])
        if tier_i not in (0, 1, 2):
            tier_i = 2

        retrieved = []
        if retriever is not None and v != "normal":
            retrieved = retriever.retrieve_for_window(
                k=cfg.retrieval.top_k,
                verdict=v,
                reasons=[r],
                family=family,
                tactic=tactic,
                dominant_service=dom_svc_col[i],
                top_resp_p=top_port_col[i],
                n_events=int(row["n_events"]),
                distinct_peers=int(row["distinct_resp_h"]),
                top_strings=ranked,
                dissenting_view=diss_i,
                periodicity_peak=float(periodicity_col[i] or 0.0),
                rule_ids=rule_ids,
                ood_knn_distance=ood_d_i,
            )

        summary_txt = render_summary(
            host=str(row["orig_h"]),
            verdict=v,
            reasons=[r],
            family=family,
            tactic=tactic,
            n_events=int(row["n_events"]),
            distinct_peers=int(row["distinct_resp_h"]),
            p_normal=float(fused_probs[i, 0]),
            ood_knn_distance=ood_d_i,
            disagreement_score=d_sc_i,
            dissenting_view=diss_i,
            string_score=s_val,
            rule_ids=rule_ids,
            retrieved=retrieved,
        )
        byte_asym_i: float | None = None
        if ws.rasters is not None and i < len(ws.rasters):
            ch1 = ws.rasters[i, 1]
            nz = ch1[np.abs(ch1) > 1e-6]
            byte_asym_i = float(np.mean(nz)) if nz.size > 0 else 0.0
        cf_hint = render_counterfactual_hint(
            verdict=v,
            reasons=[r],
            family=family,
            p_normal=float(fused_probs[i, 0]),
            theta=float(th.theta),
            tau_m=float(th.tau_m),
            ood_knn_distance=ood_d_i,
            lambda_ood=float(lambda_ood) if lambda_ood is not None else None,
            disagreement_score=d_sc_i,
            dissenting_view=diss_i,
            top_strings=ranked,
            rule_ids=rule_ids,
            periodicity_peak=float(periodicity_col[i] or 0.0),
            byte_asymmetry=byte_asym_i,
            n_events=int(row["n_events"]),
        )

        # Tier-1 fast-exit skipped Tier-2 neural encoders -> per-encoder probabilities MUST be None!
        if is_t1_skip:
            conn_probs_dict: dict[str, float] | None = None
            image_probs_dict: dict[str, float] | None = None
            views_obj = Views(conn=False, strings=False, image=False)
        else:
            conn_row = conn_probs[i] if conn_probs is not None else None
            conn_probs_dict = (
                None
                if (conn_row is None or bool(np.isnan(conn_row).any()))
                else _normalised_prob_dict(names, conn_row)
            )
            img_row = image_probs[i] if image_probs is not None else None
            image_probs_dict = (
                None
                if (img_row is None or bool(np.isnan(img_row).any()))
                else _normalised_prob_dict(names, img_row)
            )
            views_obj = Views(
                conn=True,
                strings=bool(str_list),
                image=bool(has_image and image_probs_dict is not None),
            )

        per_view = PerViewScores(
            conn_probs=conn_probs_dict,
            image_probs=image_probs_dict,
            text_malicious_prob=s_val,
            disagreement_traffic=round(d_tr_i, 4),
            disagreement_text=None if d_tx_i is None else round(d_tx_i, 4),
            disagreement_score=round(d_sc_i, 4),
            dissenting_view=diss_i,  # type: ignore[arg-type]
        )
        tier0_ids = (
            ([rid for rid, act, _ in parsed_hits if act == "normal"] or [rid for rid, _, _ in parsed_hits])
            if (v == "normal" and r == "tier0_rule")
            else [rid for rid, _, _ in parsed_hits]
        )
        class_prob, rev_prio, rule_ev = _separated_confidence(
            fused_probs[i],
            v,
            fam_i,
            reason=r,
            family_name=family,
            tactic=tactic,
            tier0_rule_ids=tier0_ids,
            disagreement_score=d_sc_i,
            ood_norm=ood_norm,
        )
        vid = (
            make_verdict_id(str(row["orig_h"]), int(row["slot"]), prov, sensor_id=norm_sensor)
            if ("orig_h" in row and "slot" in row)
            else verdict_id(row["window_id"], prov, sensor_id=norm_sensor)
        )
        out.append(
            Verdict(
                verdict_id=vid,
                severity_id=SEVERITY[v],
                sensor_id=norm_sensor,
                capture_id=capture_id,
                window_id=row["window_id"],
                host=row["orig_h"],
                start_time=float(row["slot"] * w),
                end_time=float((row["slot"] + 1) * w),
                verdict=v,  # type: ignore[arg-type]
                reasons=[r],  # type: ignore[list-item]
                family=family,
                tactic=tactic,
                confidence=round(
                    _confidence(
                        fused_probs[i],
                        v,
                        fam_i,
                        reason=r,
                        disagreement_score=d_sc_i,
                        ood_norm=ood_norm,
                    ),
                    4,
                ),
                class_probability=class_prob,
                review_priority=rev_prio,
                rule_evidence=rule_ev,
                score_origin=score_origin_i,
                routing_reason=routing_reason_i,
                tier2_skipped=is_t1_skip,
                timing_ms=round(max(0.0, float(win_timing_ms[i])), 4),
                views=views_obj,
                evidence=Evidence(
                    class_probs=_normalised_prob_dict(names, fused_probs[i]),
                    per_view=per_view,
                    ood_knn_distance=round(ood_d_i, 4),
                    ood_energy=round(float(ood_energy[i]), 4),
                    tier_reached=tier_i,  # type: ignore[arg-type]
                    string_score=s_val,
                    top_strings=ranked,
                    rule_ids=rule_ids,
                    n_events=int(row["n_events"]),
                    n_events_scored=len(ws.events[i]),
                    events_subsampled=int(row["n_events"]) > len(ws.events[i]),
                    distinct_peers=int(row["distinct_resp_h"]),
                    likely_family=likely_fam,
                    likely_family_prob=likely_fam_prob,
                    companion_warnings=warn_list,
                    retrieved=retrieved,
                    summary=summary_txt,
                    counterfactual_hint=cf_hint,
                    dissent_note=_dissent_note(v, per_view, names[0]),
                ),
                provenance=prov,
            )
        )
    return out, coverage, local_net_warning


def default_inputs(cfg: Config) -> list[Path]:
    """Committed synthetic clinic scenarios (samples/demo_synthetic/*) plus all malformed edge cases."""
    synth = synthetic_inputs(cfg)
    malformed = [p for p in sorted((cfg.paths.samples / "malformed").glob("*")) if p.is_dir()]
    if synth:
        return synth + malformed
    zeek_val = [p for p in sorted((cfg.paths.samples / "zeek").glob("*")) if p.is_dir()]
    return zeek_val + malformed


def _threshold_dict(th: Thresholds) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, val in th.model_dump().items():
        if isinstance(val, int | float) and not isinstance(val, bool):
            out[k] = float(val)
    return out


def _has_companion_zeek_logs(directory: Path) -> bool:
    """True when ``directory`` contains any non-conn Zeek companion log (dns/http/ssl/weird)."""
    return any(_find_logs(directory, log) for log in ("dns", "http", "ssl", "weird"))


def _expand_predict_inputs(path: Path, *, exclude_dir: Path | None = None) -> list[Path]:
    """Accept a single file, a single Zeek directory, or a multi-sensor/nested capture tree.

    Discovers EVERY directory containing ``conn`` or ``conn.log.labeled`` files (including BOTH a
    root capture and any nested capture subdirectories) AND any incomplete sibling/leaf sensor
    directory lacking ``conn.log`` (e.g. a DNS-only sensor next to a valid capture), so batch
    runs never silently drop nested sensors or incomplete directories.
    """
    if not path.exists() or path.is_file():
        return [path]

    excl = exclude_dir.resolve() if exclude_dir is not None else None

    def _is_skipped(p: Path) -> bool:
        if excl is not None:
            pr = p.resolve()
            if pr == excl or excl in pr.parents:
                return True
        try:
            rel = p.relative_to(path)
        except ValueError:
            return False
        return any(part.startswith(".") or part == "__pycache__" for part in rel.parts)

    all_dirs: list[Path] = []
    visited_inodes: set[tuple[int, int]] = set()

    def _walk_dirs(cur: Path) -> None:
        try:
            st = cur.stat()
            ino_key = (st.st_dev, st.st_ino)
            if st.st_ino != 0:
                if ino_key in visited_inodes:
                    return
                visited_inodes.add(ino_key)
        except OSError as exc:
            logger.bind(dir=cur.name, error=f"{type(exc).__name__}: {exc}").warning(
                "skipping unreadable directory during capture discovery"
            )
            return
        try:
            children = sorted(cur.iterdir(), key=lambda x: x.name)
        except OSError as exc:
            logger.bind(dir=cur.name, error=f"{type(exc).__name__}: {exc}").warning(
                "skipping unreadable subdirectory during capture discovery"
            )
            return
        all_dirs.append(cur)
        for child in children:
            if child.is_symlink():
                continue
            try:
                if child.is_dir() and not _is_skipped(child):
                    _walk_dirs(child)
            except OSError:
                continue

    _walk_dirs(path)
    conn_dirs = [d for d in all_dirs if _find_logs(d, "conn") or _find_labeled_conn_logs(d)]
    conn_set = set(conn_dirs)

    # Any directory (including root or an ancestor of nested captures) that directly holds companion Zeek
    # logs without its own conn.log is an incomplete sensor and MUST NOT be silently skipped.
    comp_dirs = [d for d in all_dirs if d not in conn_set and _has_companion_zeek_logs(d)]
    comp_set = set(comp_dirs)

    ancestors: set[Path] = set()
    for d in (*conn_dirs, *comp_dirs):
        cur = d.parent
        while True:
            ancestors.add(cur)
            if cur == path or cur == cur.parent:
                break
            cur = cur.parent

    empty_leaves: list[Path] = []
    for sub in all_dirs:
        if sub == path or sub in conn_set or sub in comp_set or sub in ancestors:
            continue
        if any(inc in sub.parents for inc in empty_leaves):
            continue
        try:
            has_subdirs = any(c.is_dir() and not c.is_symlink() and not _is_skipped(c) for c in sub.iterdir())
        except OSError:
            continue
        if not has_subdirs:
            empty_leaves.append(sub)

    discovered = sorted([*conn_dirs, *comp_dirs, *empty_leaves], key=lambda p: p.as_posix())
    return discovered if discovered else [path]


def _load_sibling_labels(path: Path) -> dict[str, str]:
    """Safely load optional sibling ``<name>.labels.json``; never crash prediction on a corrupt file."""
    labels_file = path.parent / f"{path.name}.labels.json"
    if not labels_file.is_file():
        return {}
    try:
        raw = json.loads(labels_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise TypeError("labels.json must contain a JSON array")
        return {
            str(r["window_id"]): str(r["group"])
            for r in raw
            if isinstance(r, dict) and "window_id" in r and "group" in r
        }
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.bind(file=labels_file.name, error=f"{type(exc).__name__}: {exc}").warning(
            "ignoring corrupt or unreadable sibling labels.json"
        )
        return {}


def _compute_display_labels(chosen: list[Path], root: Path | None = None) -> dict[Path, str]:
    """Return concise display labels, disambiguating colliding nested basenames via relative paths."""
    name_counts = Counter(p.name for p in chosen)
    labels: dict[Path, str] = {}
    for p in chosen:
        if name_counts[p.name] <= 1:
            labels[p] = p.name
            continue
        rel_label: str | None = None
        if root is not None:
            try:
                rel = p.relative_to(root).as_posix()
                if rel and rel != ".":
                    rel_label = rel
            except ValueError:
                rel_label = None
        if rel_label is not None:
            labels[p] = rel_label
        elif p.parent.name:
            labels[p] = f"{p.parent.name}/{p.name}"
        else:
            labels[p] = p.as_posix()
    seen_counts = Counter(labels.values())
    if any(c > 1 for c in seen_counts.values()):
        for p in chosen:
            if seen_counts[labels[p]] <= 1:
                continue
            parts = p.parts
            resolved_lbl = p.as_posix()
            for depth in range(2, len(parts) + 1):
                cand = "/".join(parts[-depth:])
                if sum(1 for q in chosen if "/".join(q.parts[-depth:]) == cand) == 1:
                    resolved_lbl = cand
                    break
            labels[p] = resolved_lbl
    return labels


def run_demo(
    cfg: Config,
    inputs: list[Path] | None = None,
    *,
    local_nets: str | list[str] | None = None,
    out_dir: Path | None = None,
    disable_text: bool = False,
    pseudonymize_ips: bool = False,
    pseudonym_salt: str | None = None,
    root: Path | None = None,
    policy: PolicyName = "full",
    sensor_id: str | None = None,
) -> DemoSummary:
    """Score every input, write verdicts.jsonl and summary.json, and return the validated summary."""
    chosen = inputs or default_inputs(cfg)
    th = load_thresholds(cfg.pipeline.thresholds_file)
    if policy == "conn_only":
        th = load_conn_only_thresholds(cfg, base_th=th)
    eff_disable_text = bool(disable_text or policy == "conn_only")
    try:
        accepts_with_text = "with_text" in inspect.signature(Scorer).parameters
    except TypeError, ValueError:
        accepts_with_text = False
    scorer = Scorer(cfg, with_text=not eff_disable_text) if accepts_with_text else Scorer(cfg)
    prov = scorer.provenance(cfg.pipeline.thresholds_file)
    retriever: _LazyRetriever | None = _LazyRetriever(cfg)
    eff_nets, explicit_nets = _effective_local_nets(local_nets)
    nets = parse_local_nets(eff_nets, cfg.data.local_networks)

    target_dir = out_dir or (cfg.paths.outputs / "demo")
    target_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    per_input: list[InputSummary] = []

    display_labels = _compute_display_labels(chosen, root=root)
    multi = len(chosen) > 1
    eff_salt = _resolve_pseudonym_salt(pseudonym_salt) if pseudonymize_ips else ""

    for path in chosen:
        disp = display_labels[path]
        sid = resolve_sensor_id(
            path,
            explicit_sensor_id=sensor_id,
            root=root,
            display_label=disp,
            multi_target=multi,
        )
        raw_verdicts, coverage, net_warning = _assess_with_stats(
            path,
            cfg,
            scorer,
            th,
            prov,
            local_networks=nets,
            force_local_nets=explicit_nets,
            retriever=retriever,
            display_label=disp,
            disable_text=eff_disable_text,
            sensor_id=sid,
            policy=policy,
            pseudonymize_ips=pseudonymize_ips,
            pseudonym_salt=pseudonym_salt,
            _apply_pseudonym=False,
        )
        truth = _load_sibling_labels(path)
        raw_wids = [v.window_id or "" for v in raw_verdicts]
        if pseudonymize_ips:
            scrub_disp = _scrub_ips_in_text(disp, eff_salt)
            verdicts = [_abstain(pseudonymize_verdict(v, salt=eff_salt), scrub_disp) for v in raw_verdicts]
            if net_warning:
                net_warning = _scrub_ips_in_text(net_warning, eff_salt)
            input_label = _scrub_ips_in_text(path.as_posix(), eff_salt)
        else:
            verdicts = [_abstain(v, disp) for v in raw_verdicts]
            input_label = path.as_posix()
        lines += [v.model_dump_json() for v in verdicts]
        per_input.append(
            InputSummary(
                input=input_label,
                verdicts=len(verdicts),
                by_verdict={k: sum(v.verdict == k for v in verdicts) for k in SEVERITY},
                local_host_coverage=coverage,
                local_net_warning=net_warning,
                windows=[
                    WindowSummary(
                        window_id=v.window_id,
                        verdict=v.verdict,
                        reasons=v.reasons,
                        family=v.family,
                        tactic=v.tactic,
                        confidence=None if v.confidence is None else round(v.confidence, 4),
                        class_probability=v.class_probability,
                        review_priority=v.review_priority,
                        rule_evidence=v.rule_evidence,
                        likely_family=v.evidence.likely_family if v.evidence is not None else None,
                        likely_family_prob=v.evidence.likely_family_prob if v.evidence is not None else None,
                        events_subsampled=bool(v.evidence.events_subsampled)
                        if v.evidence is not None
                        else False,
                        dissent_note=v.evidence.dissent_note if v.evidence is not None else None,
                        true_group=truth.get(raw_wid),
                        detail=v.detail,
                    )
                    for v, raw_wid in zip(verdicts, raw_wids, strict=True)
                ],
            )
        )
    write_text_atomic(target_dir / "verdicts.jsonl", "\n".join(lines) + "\n")
    for line in lines:  # round-trip strict contract verification
        Verdict.model_validate_json(line)
    summary = DemoSummary.model_validate(
        stamp(cfg, thresholds=_threshold_dict(th), provenance=prov, inputs=per_input)
    )
    write_json(target_dir / "summary.json", summary.model_dump())
    logger.bind(inputs=len(chosen), verdicts=len(lines), out=str(target_dir)).info("verdicts written")
    return summary


def run_predict(
    path: Path,
    cfg: Config,
    *,
    local_nets: str | None = None,
    out_dir: Path | None = None,
    disable_text: bool = False,
    pseudonymize_ips: bool = False,
    pseudonym_salt: str | None = None,
    policy: PolicyName = "full",
    sensor_id: str | None = None,
) -> DemoSummary:
    """Instructor unseen-input entrypoint (`just predict DIR`): score a file or folder strictly offline."""
    dest = out_dir or (cfg.paths.outputs / "predict")
    targets = _expand_predict_inputs(path, exclude_dir=dest)
    summary = run_demo(
        cfg,
        targets,
        local_nets=local_nets,
        out_dir=dest,
        disable_text=disable_text,
        pseudonymize_ips=pseudonymize_ips,
        pseudonym_salt=pseudonym_salt,
        root=path if path.is_dir() else None,
        policy=policy,
        sensor_id=sensor_id,
    )
    eff_salt = _resolve_pseudonym_salt(pseudonym_salt) if pseudonymize_ips else ""
    manifest_rows = []
    for item in summary.inputs:
        n_scored = sum(v for k, v in item.by_verdict.items() if k != "cannot_assess")
        n_abstain = int(item.by_verdict.get("cannot_assess", 0))
        manifest_rows.append(
            {
                "input": item.input,
                "status": "scored" if n_scored > 0 else "cannot_assess",
                "windows_scored": n_scored,
                "cannot_assess_count": n_abstain,
                "by_verdict": dict(item.by_verdict),
                "local_host_coverage": item.local_host_coverage,
                "local_net_warning": item.local_net_warning,
            }
        )
    root_label = _scrub_ips_in_text(path.as_posix(), eff_salt) if pseudonymize_ips else path.as_posix()
    clean_sensor = _sanitize_sensor_id(sensor_id) if sensor_id else "auto"
    manifest_sensor = (
        _scrub_ips_in_text(clean_sensor, eff_salt)[:128] if (pseudonymize_ips and sensor_id) else clean_sensor
    )
    write_json(
        dest / "manifest.json",
        stamp(
            cfg,
            root_input=root_label,
            policy=policy,
            sensor_id=manifest_sensor,
            disable_text=bool(disable_text or policy == "conn_only"),
            pseudonymize_ips=pseudonymize_ips,
            inputs_discovered=len(targets),
            inputs_scored=sum(1 for r in manifest_rows if r["status"] == "scored"),
            inputs_cannot_assess=sum(1 for r in manifest_rows if r["status"] == "cannot_assess"),
            entries=manifest_rows,
        ),
    )
    return summary


def run_calibrate_site(
    path: Path,
    cfg: Config,
    *,
    local_nets: str | None = None,
    out_path: Path | None = None,
    sensor_id: str | None = None,
) -> SiteBaseline:
    """Label-free site onboarding (`just calibrate-site DIR`): score benign site logs and save baseline JSON."""
    targets = _expand_predict_inputs(path)
    th = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    prov = scorer.provenance(cfg.pipeline.thresholds_file)
    eff_nets, explicit_nets = _effective_local_nets(local_nets)
    nets = parse_local_nets(eff_nets, cfg.data.local_networks)
    display_labels = _compute_display_labels(targets, root=path if path.is_dir() else None)
    multi = len(targets) > 1

    all_verdicts: list[Verdict] = []
    for target in targets:
        sid = resolve_sensor_id(
            target,
            explicit_sensor_id=sensor_id,
            root=path if path.is_dir() else None,
            display_label=display_labels[target],
            multi_target=multi,
        )
        vs = assess(
            target,
            cfg,
            scorer,
            th,
            prov,
            local_networks=nets,
            force_local_nets=explicit_nets,
            retriever=None,
            display_label=display_labels[target],
            sensor_id=sid,
        )
        all_verdicts.extend(vs)
    # Use actual per-window Tier-2 inference timing_ms (never repeated folder mean!).
    tier2_latencies = [
        float(v.timing_ms)
        for v in all_verdicts
        if v.timing_ms is not None and not v.tier2_skipped and v.verdict != "cannot_assess"
    ]
    if not tier2_latencies:
        tier2_latencies = [
            float(v.timing_ms)
            for v in all_verdicts
            if v.timing_ms is not None and v.verdict != "cannot_assess"
        ]
    return calibrate_site_from_verdicts(
        verdicts=all_verdicts,
        out_path=out_path or cfg.monitoring.baseline_file,
        site_source=path.as_posix(),
        latencies_ms=tier2_latencies or None,
        psi_bins=cfg.monitoring.psi_bins,
    )
