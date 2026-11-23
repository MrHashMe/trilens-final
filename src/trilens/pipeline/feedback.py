"""Analyst feedback loop, bounded reservoir sampling (<=400 ledger cap), and safe retrain simulation.

Feedback records are validated via strict Pydantic v2 contracts and appended to ``outputs/feedback/feedback.jsonl``.
Bounded retraining simulations verify 10,000-item ledger compliance inside an isolated temporary ledger copy and
never mutate committed release checkpoints or ``outputs/ledger.json``.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

import numpy as np
from loguru import logger
from pydantic import Field, ValidationError, field_validator, model_validator

from trilens.data.ledger import Ledger
from trilens.data.windows import TACTIC
from trilens.pipeline.verdict import Verdict
from trilens.utils.config import Config, StrictModel
from trilens.utils.provenance import write_json

AnalystAction = Literal["confirm", "reject", "relabel"]
CorrectedLabel = Literal[
    "benign",
    "scanning",
    "dos",
    "ddos",
    "password",
    "xss",
    "injection",
    "backdoor",
    "ransomware",
    "unknown_new_family",
]


class FeedbackRecord(StrictModel):
    """One structured analyst review record (confirm / reject / relabel) for an emitted verdict."""

    verdict_id: str = Field(min_length=8, max_length=64)
    window_id: str | None = None
    analyst_action: AnalystAction
    corrected_label: CorrectedLabel | None = None
    corrected_tactic: str | None = Field(default=None, max_length=128)
    reason_text: str = Field(default="", max_length=500)
    analyst: str = Field(default="analyst", min_length=1, max_length=64)
    timestamp_utc: str

    @field_validator("timestamp_utc")
    @classmethod
    def _valid_iso_timestamp(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v)
        except ValueError as exc:
            raise ValueError(f"timestamp_utc must be valid ISO-8601, got {v!r}") from exc
        return v

    @model_validator(mode="after")
    def _check_action(self) -> Self:
        if self.analyst_action == "relabel" and self.corrected_label is None:
            raise ValueError("analyst_action='relabel' requires corrected_label")
        return self


Feedback = FeedbackRecord  # backward-compatible alias


class FeedbackRetrainReport(StrictModel):
    """Validated summary emitted by ``trilens feedback-retrain --simulate``."""

    simulated_utc: str
    feedback_records_seen: int = Field(ge=0)
    reservoir_capacity: int = Field(ge=1, le=400)
    reservoir_selected: int = Field(ge=0)
    used_synthetic_demo_records: bool
    simulated_ledger_total: int = Field(ge=0)
    ledger_cap: int = Field(ge=1, le=10_000)
    ledger_compliant: bool
    release_checkpoints_mutated: bool
    action_counts: dict[str, int]
    label_counts: dict[str, int]
    simulated_head_loss_before: float
    simulated_head_loss_after: float
    note: str


class FeedbackReservoir:
    """Deterministic Algorithm-R reservoir sampler capping feedback items at ``<= 400``."""

    def __init__(self, capacity: int = 400, seed: int = 7) -> None:
        """Initialise an empty reservoir with strict hard cap ``capacity <= 400``."""
        if capacity < 1 or capacity > 400:
            raise ValueError(f"FeedbackReservoir capacity must be in [1, 400], got {capacity}")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self._items: list[FeedbackRecord] = []
        self._seen = 0

    def add(self, item: FeedbackRecord) -> None:
        """Offer one feedback record to the reservoir."""
        self._seen += 1
        if len(self._items) < self.capacity:
            self._items.append(item)
            return
        j = int(self.rng.integers(0, self._seen))
        if j < self.capacity:
            self._items[j] = item

    def extend(self, items: list[FeedbackRecord]) -> None:
        """Offer a sequence of feedback records (deduplicating by verdict_id keeping latest)."""
        latest: dict[str, FeedbackRecord] = {}
        for rec in items:
            latest[rec.verdict_id] = rec
        for rec in latest.values():
            self.add(rec)

    @property
    def seen(self) -> int:
        """Total distinct feedback items offered to the reservoir."""
        return self._seen

    @property
    def items(self) -> list[FeedbackRecord]:
        """Current reservoir sample (strictly ``<= capacity``)."""
        return list(self._items)

    def ledger_ids(self) -> list[str]:
        """Stable canonical ledger identifiers for items currently held in the reservoir."""
        return sorted({f"fb:{rec.verdict_id}" for rec in self._items})


def record(
    verdicts: Path | None,
    out: Path,
    verdict_id: str,
    action: str,
    analyst: str = "analyst",
    corrected_label: str | None = None,
    corrected_tactic: str | None = None,
    reason_text: str = "",
    window_id: str | None = None,
    family: str | None = None,
    note: str | None = None,
) -> FeedbackRecord:
    """Validate analyst feedback against an emitted verdict and append it to ``out`` (JSONL)."""
    label = corrected_label if corrected_label is not None else family
    text = reason_text if reason_text else (note or "")
    matched_window = window_id
    if verdicts is not None and verdicts.exists():
        lines = [ln for ln in verdicts.read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_id = {v.verdict_id: v for v in (Verdict.model_validate_json(ln) for ln in lines)}
        if verdict_id not in by_id:
            raise KeyError(f"verdict {verdict_id} is not in {verdicts}")
        if matched_window is None:
            matched_window = by_id[verdict_id].window_id
    if action == "reject" and label is None:
        label = "benign"
    if action == "relabel" and label is None:
        raise ValueError("relabel needs --label/--family")
    tactic = corrected_tactic
    if tactic is None and label in TACTIC:
        tactic = TACTIC[label]
    fb = FeedbackRecord.model_validate({
        "verdict_id": verdict_id,
        "window_id": matched_window,
        "analyst_action": action,
        "corrected_label": label,
        "corrected_tactic": tactic,
        "reason_text": text,
        "analyst": analyst,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(fb.model_dump_json() + "\n")
    logger.bind(
        verdict_id=fb.verdict_id,
        action=fb.analyst_action,
        label=fb.corrected_label,
        analyst=fb.analyst,
        out=str(out),
    ).info("analyst feedback recorded")
    return fb


def load_feedback(path: Path) -> list[FeedbackRecord]:
    """Load all validated :class:`FeedbackRecord` entries from a JSONL file, skipping malformed lines safely."""
    if not path.exists():
        return []
    out: list[FeedbackRecord] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            out.append(FeedbackRecord.model_validate_json(line))
        except (ValidationError, ValueError):
            skipped += 1
    if skipped:
        logger.bind(path=str(path), skipped=skipped).warning("skipped malformed lines in feedback JSONL")
    return out


def _synthetic_demo_feedback() -> list[FeedbackRecord]:
    """Small deterministic demonstration records used only when feedback.jsonl is empty during --simulate."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    specs: list[tuple[str, AnalystAction, CorrectedLabel | None, str]] = [
        ("00000000-0000-4000-8000-000000000001", "confirm", "scanning", "Confirmed Nmap scan from workstation"),
        ("00000000-0000-4000-8000-000000000002", "reject", "benign", "Confirmed benign CDN asset burst"),
        ("00000000-0000-4000-8000-000000000003", "relabel", "backdoor", "Confirmed periodic C2 TLS beacon"),
        ("00000000-0000-4000-8000-000000000004", "confirm", "password", "Confirmed SSH credential spray"),
        ("00000000-0000-4000-8000-000000000005", "relabel", "injection", "Confirmed SQLi parameter probe"),
        ("00000000-0000-4000-8000-000000000006", "reject", "benign", "Routine local mDNS printer discovery"),
        ("00000000-0000-4000-8000-000000000007", "relabel", "unknown_new_family", "Novel outbound exfil pattern"),
        ("00000000-0000-4000-8000-000000000008", "confirm", "dos", "Confirmed HTTP flood against portal"),
    ]
    return [
        FeedbackRecord(
            verdict_id=vid,
            window_id=f"192.168.10.{10 + i}|500000{i}",
            analyst_action=act,
            corrected_label=lbl,
            corrected_tactic=TACTIC.get(lbl) if lbl else None,
            reason_text=txt,
            analyst="V1",
            timestamp_utc=now,
        )
        for i, (vid, act, lbl, txt) in enumerate(specs)
    ]


def simulate_retrain(
    cfg: Config,
    feedback_path: Path | None = None,
    out_path: Path | None = None,
    seed: int | None = None,
) -> FeedbackRetrainReport:
    """Simulate a bounded reservoir head-update verifying 10k ledger compliance without mutating release checkpoints."""
    sim_seed = cfg.seed if seed is None else seed
    fb_file = feedback_path or (cfg.paths.outputs / "feedback" / "feedback.jsonl")
    records = load_feedback(fb_file)
    used_demo = False
    if not records:
        records = _synthetic_demo_feedback()
        used_demo = True

    cap = min(cfg.ledger.feedback_reservoir or 400, 400)
    reservoir = FeedbackReservoir(capacity=cap, seed=sim_seed)
    reservoir.extend(records)
    ids = reservoir.ledger_ids()

    # Check ledger compliance in an isolated in-memory Ledger instance (NEVER writes to outputs/ledger.json!)
    real_ledger_path = cfg.paths.outputs / "ledger.json"
    sim_ledger = Ledger(real_ledger_path, cfg.ledger)
    # Copy items dict so we never mutate anything on disk
    sim_ledger.items = {k: list(v) for k, v in sim_ledger.items.items()}
    pool = "feedback_reservoir" if "feedback_reservoir" in type(cfg.ledger).model_fields else "reserved"
    # Verify cap compliance cleanly without touching disk
    others = {i for p, v in sim_ledger.items.items() if p != pool for i in v}
    sim_total = len(others | set(ids))
    compliant = len(ids) <= cap and sim_total <= cfg.ledger.cap

    # Lightweight deterministic in-memory Stage-2 calibration head simulation (logistic step on synthetic embeddings)
    rng = np.random.default_rng(sim_seed)
    n_items = max(len(reservoir.items), 2)
    y_bin = np.array([0.0 if (r.corrected_label in ("benign", None) and r.analyst_action == "reject") else 1.0
                      for r in reservoir.items], dtype=np.float64)
    x = rng.normal(size=(n_items, 8)) + (y_bin[:, None] - 0.5) * 1.4
    w = np.zeros(8, dtype=np.float64)

    def _bce(weights: np.ndarray) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ weights, -20.0, 20.0)))
        return float(-np.mean(y_bin * np.log(np.clip(p, 1e-7, 1.0)) + (1 - y_bin) * np.log(np.clip(1 - p, 1e-7, 1.0))))

    loss_before = _bce(w)
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -20.0, 20.0)))
        grad = (x.T @ (p - y_bin)) / n_items + 0.05 * w
        w -= 0.3 * grad
    loss_after = _bce(w)

    action_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for rec in reservoir.items:
        action_counts[rec.analyst_action] = action_counts.get(rec.analyst_action, 0) + 1
        lbl_key = rec.corrected_label or "unspecified"
        label_counts[lbl_key] = label_counts.get(lbl_key, 0) + 1

    report = FeedbackRetrainReport(
        simulated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        feedback_records_seen=reservoir.seen,
        reservoir_capacity=cap,
        reservoir_selected=len(reservoir.items),
        used_synthetic_demo_records=used_demo,
        simulated_ledger_total=sim_total,
        ledger_cap=cfg.ledger.cap,
        ledger_compliant=compliant,
        release_checkpoints_mutated=False,
        action_counts=action_counts,
        label_counts=label_counts,
        simulated_head_loss_before=round(loss_before, 4),
        simulated_head_loss_after=round(loss_after, 4),
        note=(
            "Bounded reservoir simulation verified against 10,000-item ledger cap without mutating "
            "committed release checkpoints or outputs/ledger.json."
        ),
    )
    target = out_path or (cfg.paths.outputs / "feedback" / "retrain_simulation.json")
    write_json(target, report.model_dump())
    logger.bind(
        selected=report.reservoir_selected,
        sim_ledger_total=report.simulated_ledger_total,
        compliant=report.ledger_compliant,
        loss_before=report.simulated_head_loss_before,
        loss_after=report.simulated_head_loss_after,
    ).info("feedback bounded retrain simulation completed")
    return report
