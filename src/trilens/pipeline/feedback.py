"""Analyst feedback on a verdict (mock of the final-stage review loop): validated, appended to a JSONL reservoir.

Feedback items never enter training automatically: any later use must be registered in the 10k ledger's
``reserved`` pool first (docs/decisions.md D-LEDGER).
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from trilens.data.windows import TACTIC
from trilens.pipeline.verdict import Verdict
from trilens.utils.config import StrictModel


class Feedback(StrictModel):
    """One analyst judgement on one verdict."""

    verdict_id: str = Field(min_length=36, max_length=36)
    action: Literal["confirm", "reject", "relabel"]
    family: Literal[tuple(TACTIC)] | None = None  # type: ignore[valid-type]  # a TON_IoT attack family
    note: str = Field(default="", max_length=500)
    analyst: str = Field(min_length=1, max_length=64)
    utc: str


def record(verdicts: Path, out: Path, verdict_id: str, action: str, analyst: str, family: str | None = None,
           note: str = "") -> Feedback:
    """Validate feedback against an emitted verdict id and append it to ``out``."""
    lines = verdicts.read_text(encoding="utf-8").splitlines()
    known = {Verdict.model_validate_json(line).verdict_id for line in lines if line}
    if verdict_id not in known:
        raise KeyError(f"verdict {verdict_id} is not in {verdicts}")
    if (action == "relabel") != (family is not None):
        raise ValueError("relabel needs --family; confirm/reject take none")
    fb = Feedback.model_validate({"verdict_id": verdict_id, "action": action, "family": family, "note": note,
                                  "analyst": analyst, "utc": datetime.now(UTC).isoformat(timespec="seconds")})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(fb.model_dump_json() + "\n")
    return fb
