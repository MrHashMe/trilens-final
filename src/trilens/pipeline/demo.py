"""`trilens demo`: raw Zeek logs in, one validated verdict per host-window out (outputs/demo/).

Path: read_zeek -> row validation -> host-windows -> features -> Tier 0 rules + conn model + string model ->
open-world decision with validation-chosen thresholds -> Verdict (strict Pydantic) -> JSON lines. Input that
cannot be assessed gets a structured ``cannot_assess`` verdict with a reason code, never an exception.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger
from pydantic import Field, ValidationError

from trilens.data.dataset import classes, window_set
from trilens.data.schema import RECORDS
from trilens.data.windows import TACTIC, build_windows, local_hosts
from trilens.data.zeek import InputError, read_zeek, split_rejects
from trilens.evaluation.calibration import softmax
from trilens.pipeline.triage import Scorer, Thresholds, decide, load_thresholds
from trilens.pipeline.verdict import (
    SEVERITY,
    Evidence,
    Provenance,
    Reason,
    Verdict,
    VerdictLabel,
    Views,
    cannot_assess,
    verdict_id,
)
from trilens.utils.config import Config, StrictModel
from trilens.utils.provenance import stamp, write_json


class WindowSummary(StrictModel):
    """One verdict as summary.json lists it, with the window's true group when the input has labels."""

    window_id: str | None
    verdict: VerdictLabel
    reasons: list[Reason] = Field(min_length=1)
    family: str | None
    confidence: float | None = Field(ge=0.0, le=1.0)
    true_group: str | None
    detail: str | None


class InputSummary(StrictModel):
    """Verdict counts and per-window verdicts for one demo input."""

    input: str
    verdicts: int = Field(ge=0)
    by_verdict: dict[VerdictLabel, int]
    windows: list[WindowSummary]


class DemoSummary(StrictModel):
    """outputs/demo/summary.json: provenance stamp, the thresholds in force and every input's verdicts."""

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
        logger.bind(input=source, window_id=v.window_id, host=v.host, reasons=v.reasons, detail=v.detail).info(
            "abstained")
    return v


def contract_rejects(rows: pl.DataFrame, source: str) -> tuple[pl.DataFrame, dict[str, int]]:
    """Check every row against the strict ConnRecord contract; drop and count violations, never raise.

    Args:
        rows: Canonical rows that passed the column-wise parse and domain rules (``split_rejects``).
        source: Input name for the log line.

    Returns:
        The contract-valid rows and the reject counts, keyed ``contract_<first failing field>``.
    """
    bad: dict[int, str] = {}
    for off in range(0, rows.height, 20_000):  # in slices: one call holds every row's dict and ConnRecord at once
        try:
            RECORDS.validate_python(rows.slice(off, 20_000).to_dicts())
        except ValidationError as e:
            for err in e.errors():  # loc = (row index in the slice, field, ...)
                bad.setdefault(off + int(err["loc"][0]), f"contract_{err['loc'][1]}")
    if not bad:
        return rows, {}
    counts = dict(Counter(bad.values()))
    logger.bind(source=source).warning("rows rejected by the ConnRecord contract", rejects=counts,
                                       kept=rows.height - len(bad))
    return rows.filter(~pl.int_range(pl.len()).is_in(list(bad))), counts


def assess(path: Path, cfg: Config, scorer: Scorer, th: Thresholds, prov: Provenance) -> list[Verdict]:
    """Verdicts for one Zeek log directory or conn log file; a failure anywhere is a structured verdict."""
    try:
        return _assess_rows(read_zeek(path, cfg.pipeline.max_input_bytes), path, cfg, scorer, th, prov)
    except InputError as e:
        return [cannot_assess(e.reason, e.detail, prov)]
    except Exception as e:  # parser gap, or a failure in windows, features or scoring: still a structured answer
        logger.bind(input=path.name).exception("unexpected failure assessing input")
        return [cannot_assess("malformed_input", f"{type(e).__name__}: {e}", prov)]


def _assess_rows(raw: pl.DataFrame, path: Path, cfg: Config, scorer: Scorer, th: Thresholds,
                 prov: Provenance) -> list[Verdict]:
    """Verdicts for the parsed rows of one input: row validation, host-windows, scoring, decision."""
    rows, rejects = split_rejects(raw, path.name)
    rows, contract = contract_rejects(rows, path.name)
    rejects |= contract
    if rows.height == 0:
        return [cannot_assess("no_valid_records", f"all {raw.height} records failed validation: {rejects}", prov)]
    local = local_hosts(rows["orig_h"], cfg.data.local_networks)
    if not local:
        return [cannot_assess("no_local_hosts", f"no originator inside {cfg.data.local_networks}", prov)]
    meta, events = build_windows(rows, cfg.data, local)
    small = meta["n_events"] < cfg.pipeline.min_events_to_assess
    out = [cannot_assess("too_few_events", f"{n} events < {cfg.pipeline.min_events_to_assess}", prov, wid, host)
           for wid, host, n in meta.filter(small).select("window_id", "orig_h", "n_events").iter_rows()]
    meta = meta.filter(~small)
    if meta.height == 0:
        return out
    events = events.filter(pl.col("window_id").is_in(meta["window_id"].implode())).sort("window_id", "pos")
    ws = window_set(meta, events, cfg.data.local_networks, np.zeros(meta.height, dtype=np.int64))

    probs = softmax(scorer.conn_logits(ws), th.temperature)
    strings = [list(s or []) for s in meta["strings"].to_list()]
    s_score = scorer.string_scores(strings)
    rules = scorer.rule_hits(ws)
    verdict, reason, family_idx = decide(probs, s_score, rules, th.theta, th.tau_m, th.tau_s)
    names, w = classes(cfg), cfg.data.window_seconds
    rule_tactic = {r.id: r.tactic for r in scorer.rules.rules}
    for i, row in enumerate(meta.iter_rows(named=True)):
        v, r = str(verdict[i]), str(reason[i])
        family = names[int(family_idx[i])] if family_idx[i] >= 0 else None
        rule_ids = [h.split(":")[0] for h in rules[i]]
        tactic = TACTIC.get(family) if family else (rule_tactic.get(rule_ids[0]) if rule_ids else None)
        ranked = sorted(strings[i], key=lambda s: -scorer.cache.get(s, 0.0))[:5]
        out.append(Verdict(
            verdict_id=verdict_id(row["window_id"], prov), severity_id=SEVERITY[v], window_id=row["window_id"],
            host=row["orig_h"], start_time=float(row["slot"] * w), end_time=float((row["slot"] + 1) * w),
            verdict=v, reasons=[r], family=family, tactic=tactic,  # type: ignore[arg-type]
            confidence=_confidence(probs[i], v, int(family_idx[i])), views=Views(conn=True, strings=bool(strings[i])),
            evidence=Evidence(
                class_probs={n: round(float(p), 4) for n, p in zip(names, probs[i], strict=True)},
                string_score=None if np.isnan(s_score[i]) else float(s_score[i]), top_strings=ranked,
                rule_ids=rule_ids, n_events=row["n_events"], n_events_scored=len(ws.events[i]),
                distinct_peers=row["distinct_resp_h"]),
            provenance=prov))
    return out


def _confidence(p: np.ndarray, verdict: str, family: int) -> float:
    """Probability behind the verdict: P(normal), P(named family), else the largest class probability."""
    return float(p[0] if verdict == "normal" else p[family] if family >= 0 else p.max())


def default_inputs(cfg: Config) -> list[Path]:
    """Every sample input: rebuilt validation windows (samples/zeek/*) and the committed malformed cases."""
    found = [p for d in ("zeek", "malformed") for p in sorted((cfg.paths.samples / d).glob("*")) if p.is_dir()]
    return found


def run_demo(cfg: Config, inputs: list[Path] | None = None) -> DemoSummary:
    """Score every input, write outputs/demo/verdicts.jsonl and summary.json, and return the summary.

    Args:
        cfg: Validated configuration.
        inputs: Zeek log directories or conn log files; default: every sample input (``default_inputs``).

    Returns:
        The validated summary, as written to summary.json.
    """
    inputs = inputs or default_inputs(cfg)
    th = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    prov = scorer.provenance(cfg.pipeline.thresholds_file)
    out_dir = cfg.paths.outputs / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines, per_input = [], []
    for path in inputs:
        verdicts = [_abstain(v, path.name) for v in assess(path, cfg, scorer, th, prov)]
        lines += [v.model_dump_json() for v in verdicts]
        labels_file = path.parent / f"{path.name}.labels.json"
        truth = {r["window_id"]: r["group"] for r in json.loads(labels_file.read_text(encoding="utf-8"))} \
            if labels_file.exists() else {}
        per_input.append(InputSummary(
            input=path.as_posix(), verdicts=len(verdicts),
            by_verdict={k: sum(v.verdict == k for v in verdicts) for k in SEVERITY},
            windows=[WindowSummary(window_id=v.window_id, verdict=v.verdict, reasons=v.reasons, family=v.family,
                                   confidence=None if v.confidence is None else round(v.confidence, 4),
                                   true_group=truth.get(v.window_id or ""), detail=v.detail) for v in verdicts]))
    (out_dir / "verdicts.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for line in lines:  # what we wrote must parse back under the strict contract
        Verdict.model_validate_json(line)
    summary = DemoSummary.model_validate(stamp(
        cfg, thresholds=th.model_dump(include={"temperature", "theta", "tau_m", "tau_s"}), provenance=prov,
        inputs=per_input))
    write_json(out_dir / "summary.json", summary.model_dump())
    logger.bind(inputs=len(inputs), verdicts=len(lines)).info("demo verdicts written")
    return summary
