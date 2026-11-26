"""Analyst feedback loop, bounded reservoir sampling (<=400 ledger cap), and safe embedding-space dry-run retrain.

Feedback records are validated via strict Pydantic v2 contracts and appended to ``outputs/feedback/feedback.jsonl``.
Bounded retraining dry-runs (``trilens feedback-retrain --simulate``) fit an L2-regularized logistic calibration head
over real frozen TriLens embeddings of reservoir-sampled feedback records (anchored with real benign validation
embeddings), verify 10,000-item ledger compliance in memory, and never overwrite ``checkpoints/release/`` or
``outputs/ledger.json``.
"""

import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self, get_args

import numpy as np
from loguru import logger
from pydantic import Field, ValidationError, field_validator, model_validator

from trilens.data.ledger import Ledger
from trilens.data.windows import TACTIC
from trilens.pipeline.verdict import Verdict
from trilens.utils.config import Config, StrictModel, config_hash
from trilens.utils.provenance import git_sha, write_json

_FORBIDDEN_CTRL_BIDI_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)
_BIDI_ZERO_WIDTH_RE = re.compile(r"[\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]+")
_CTRL_NON_PRINT_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")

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
FeedbackDisposition = Literal[
    "",
    "confirmed_benign",
    "confirmed_malicious_family",
    "appropriate_referral_unresolved",
    "corrected_benign",
    "corrected_attack_family",
]
PromotionStatus = Literal["approved", "rejected", "insufficient_evidence"]
_VALID_CORRECTED_LABELS = frozenset(get_args(CorrectedLabel))
CV_REFERENCE_NOTE = "constant-logit p=0.5 reference (ln 2 = 0.6931)"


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
    original_verdict: str = ""
    original_family: str = ""
    score_origin: str = ""
    sensor_id: str = Field(default="default", min_length=1, max_length=128)
    capture_id: str = ""
    disposition: FeedbackDisposition = ""

    @field_validator("sensor_id")
    @classmethod
    def _clean_sensor_id(cls, v: str) -> str:
        if _FORBIDDEN_CTRL_BIDI_RE.search(v):
            raise ValueError("sensor_id must not contain control or Unicode Bidi/zero-width characters")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("sensor_id cannot be blank")
        return cleaned

    @field_validator("corrected_label", mode="before")
    @classmethod
    def _empty_label_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("analyst")
    @classmethod
    def _non_blank_analyst(cls, v: str) -> str:
        if _FORBIDDEN_CTRL_BIDI_RE.search(v):
            raise ValueError("analyst must not contain control or Unicode Bidi/zero-width characters")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("analyst identifier cannot be blank")
        return cleaned

    @field_validator("reason_text")
    @classmethod
    def _clean_reason_text(cls, v: str) -> str:
        cleaned = _BIDI_ZERO_WIDTH_RE.sub("", v)
        cleaned = _CTRL_NON_PRINT_RE.sub(" ", cleaned)
        return " ".join(cleaned.split())[:500]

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
    """Validated summary emitted by ``trilens feedback-retrain --simulate`` (non-mutating dry-run)."""

    git_sha: str | None = None
    config_hash: str | None = None
    simulated_utc: str
    feedback_source: str = "outputs/feedback/sample_feedback.jsonl"
    feedback_records_seen: int = Field(ge=0)
    reservoir_capacity: int = Field(ge=1, le=400)
    reservoir_selected: int = Field(ge=0)
    used_synthetic_demo_records: bool
    embedding_source: str = "frozen_trilens_z_fused"
    embedding_dim: int = Field(default=256, ge=1)
    matched_real_windows: int = Field(default=0, ge=0)
    matched_feedback_classes: int = Field(default=0, ge=0)
    unresolved_feedback_excluded: int = Field(default=0, ge=0)
    anchor_benign_windows: int = Field(default=0, ge=0)
    simulated_ledger_total: int = Field(ge=0)
    ledger_cap: int = Field(ge=1, le=10_000)
    ledger_compliant: bool
    release_checkpoints_mutated: bool
    action_counts: dict[str, int]
    label_counts: dict[str, int]
    simulated_head_loss_before: float
    simulated_head_loss_after: float
    cv_folds: int = Field(default=3, ge=0)
    cv_oof_loss_before: float | None = None
    cv_oof_loss_after: float | None = None
    cv_oof_accuracy: float | None = None
    cv_passed: bool = False
    cv_reference_note: str = CV_REFERENCE_NOTE
    benign_fpr_gate_n_windows: int = Field(default=0, ge=0)
    benign_fpr_before: float | None = None
    benign_fpr_after: float | None = None
    benign_fpr_delta: float | None = None
    shadow_head_benign_fpr: float | None = None
    n_benign_flipped_to_esc: int | None = Field(default=None, ge=0)
    n_esc_flipped_to_benign: int | None = Field(default=None, ge=0)
    one_sided_95_binomial_upper_bound: float | None = Field(default=None, ge=0.0, le=1.0)
    benign_fpr_gate_max_delta: float = Field(default=0.005, ge=0.0)
    benign_fpr_gate_passed: bool = False
    shadow_promotion_allowed: bool = False
    promotion_status: PromotionStatus = "insufficient_evidence"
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
        """Offer a sequence of feedback records (deduplicating by ``(sensor_id, verdict_id)`` keeping latest)."""
        latest: dict[tuple[str, str], FeedbackRecord] = {}
        for rec in items:
            key = ((rec.sensor_id or "default").strip() or "default", rec.verdict_id)
            latest[key] = rec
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
        out: set[str] = set()
        for rec in self._items:
            sid = (rec.sensor_id or "default").strip() or "default"
            out.add(f"fb:{rec.verdict_id}" if sid == "default" else f"fb:{sid}:{rec.verdict_id}")
        return sorted(out)


def resolve_feedback_disposition(
    action: str,
    *,
    original_verdict: str = "",
    original_family: str = "",
    corrected_label: str | None = None,
    explicit_disposition: str = "",
) -> tuple[FeedbackDisposition, str | None]:
    """Resolve explicit disposition & effective label so Confirm never silently maps benign/anomalous to attack."""
    lbl = corrected_label.strip() if isinstance(corrected_label, str) and corrected_label.strip() else None
    orig_v = (original_verdict or "").strip().lower()
    orig_f = (original_family or "").strip().lower()
    if orig_f == "normal":
        orig_f = "benign"
    if lbl == "normal":
        lbl = "benign"

    if explicit_disposition:
        disp = explicit_disposition.strip()
        if disp == "confirmed_benign":
            return "confirmed_benign", lbl or "benign"
        if disp == "corrected_benign":
            return "corrected_benign", "benign"
        if disp == "appropriate_referral_unresolved":
            return "appropriate_referral_unresolved", None
        if disp == "confirmed_malicious_family":
            resolved = lbl or (orig_f if orig_f in _VALID_CORRECTED_LABELS else None)
            return "confirmed_malicious_family", resolved
        if disp == "corrected_attack_family":
            return "corrected_attack_family", lbl
        raise ValueError(f"unsupported feedback disposition: {explicit_disposition!r}")

    if action == "confirm":
        if orig_v == "normal":
            return "confirmed_benign", "benign"
        if orig_v == "anomalous":
            return "appropriate_referral_unresolved", None
        if orig_v == "malicious":
            resolved = lbl or (orig_f if orig_f in _VALID_CORRECTED_LABELS else None)
            return "confirmed_malicious_family", resolved
        if lbl == "benign":
            return "confirmed_benign", "benign"
        if lbl is not None:
            return "confirmed_malicious_family", lbl
        return "", None

    if action == "reject" and lbl is None:
        lbl = "benign"
    if lbl == "benign":
        return "corrected_benign", "benign"
    if lbl is not None:
        return "corrected_attack_family", lbl
    return "", None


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
    *,
    verdict: Verdict | None = None,
    original_verdict: str = "",
    original_family: str = "",
    score_origin: str = "",
    sensor_id: str | None = None,
    capture_id: str | None = None,
    disposition: str = "",
) -> FeedbackRecord:
    """Validate analyst feedback against an emitted verdict and append it to ``out`` (JSONL)."""
    raw_label = corrected_label if corrected_label is not None else family
    text = reason_text if reason_text else (note or "")
    matched_verdict: Verdict | None = verdict
    if matched_verdict is None and verdicts is not None and verdicts.exists():
        by_id: dict[str, Verdict] = {}
        skipped_lines = 0
        for line_no, ln in enumerate(verdicts.read_text(encoding="utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            try:
                v_item = Verdict.model_validate_json(ln)
            except (ValidationError, ValueError) as exc:
                skipped_lines += 1
                if skipped_lines <= 5:
                    logger.bind(path=str(verdicts), line=line_no, error=str(exc)).warning(
                        "skipping malformed line in verdicts.jsonl during feedback lookup"
                    )
                continue
            by_id[v_item.verdict_id] = v_item
        if verdict_id not in by_id:
            raise KeyError(f"verdict {verdict_id} is not in {verdicts}")
        matched_verdict = by_id[verdict_id]

    matched_window = window_id
    eff_orig_verdict = original_verdict
    eff_orig_family = original_family
    eff_score_origin = score_origin
    eff_sensor_id = (sensor_id or "").strip()
    eff_capture_id = capture_id if capture_id is not None else ""
    if matched_verdict is not None:
        if matched_window is None:
            matched_window = matched_verdict.window_id
        if not eff_orig_verdict:
            eff_orig_verdict = matched_verdict.verdict
        if not eff_orig_family and matched_verdict.family:
            eff_orig_family = matched_verdict.family
        if not eff_score_origin:
            eff_score_origin = matched_verdict.score_origin
        if not eff_sensor_id:
            eff_sensor_id = matched_verdict.sensor_id
        if not eff_capture_id:
            eff_capture_id = matched_verdict.capture_id
    if not eff_sensor_id:
        eff_sensor_id = "default"

    if action == "relabel" and not (isinstance(raw_label, str) and raw_label.strip()):
        raise ValueError("relabel needs --label/--family")

    resolved_disp, label = resolve_feedback_disposition(
        action,
        original_verdict=eff_orig_verdict,
        original_family=eff_orig_family,
        corrected_label=raw_label,
        explicit_disposition=disposition,
    )
    tactic = corrected_tactic
    if tactic is None and label in TACTIC:
        tactic = TACTIC[label]
    elif tactic is None and resolved_disp == "confirmed_malicious_family" and matched_verdict is not None:
        tactic = matched_verdict.tactic

    clean_analyst = " ".join(_CTRL_NON_PRINT_RE.sub(" ", _BIDI_ZERO_WIDTH_RE.sub("", analyst or "")).split())
    clean_sensor = " ".join(
        _CTRL_NON_PRINT_RE.sub(" ", _BIDI_ZERO_WIDTH_RE.sub("", eff_sensor_id or "")).split()
    )
    fb = FeedbackRecord.model_validate(
        {
            "verdict_id": verdict_id,
            "window_id": matched_window,
            "analyst_action": action,
            "corrected_label": label,
            "corrected_tactic": tactic,
            "reason_text": text,
            "analyst": (clean_analyst[:64] if clean_analyst else "analyst"),
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "original_verdict": eff_orig_verdict,
            "original_family": eff_orig_family,
            "score_origin": eff_score_origin,
            "sensor_id": (clean_sensor[:128] if clean_sensor else "default"),
            "capture_id": eff_capture_id,
            "disposition": resolved_disp,
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(fb.model_dump_json() + "\n")
    logger.bind(
        verdict_id=fb.verdict_id,
        sensor_id=fb.sensor_id,
        action=fb.analyst_action,
        disposition=fb.disposition,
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
        except ValidationError, ValueError:
            skipped += 1
    if skipped:
        logger.bind(path=str(path), skipped=skipped).warning("skipped malformed lines in feedback JSONL")
    return out


def _binary_target(rec: FeedbackRecord) -> float | None:
    """Map analyst feedback to a supervised binary target (0.0=benign, 1.0=malicious, None=unresolved/excluded)."""
    disp = rec.disposition
    if disp in ("confirmed_benign", "corrected_benign"):
        return 0.0
    if disp in ("confirmed_malicious_family", "corrected_attack_family"):
        return 1.0
    if disp == "appropriate_referral_unresolved":
        return None
    # Legacy rows without explicit disposition:
    if rec.corrected_label == "benign":
        return 0.0
    if rec.analyst_action == "reject" and rec.corrected_label is None:
        return 0.0
    if rec.corrected_label is not None:
        return 1.0
    # Legacy unlabeled confirm row (action="confirm", corrected_label=None, disposition=""): exclude from training!
    return None


def _one_sided_binomial_upper_bound(k: int, n: int, alpha: float = 0.05) -> float | None:
    """Exact one-sided Clopper-Pearson ``(1 - alpha)`` upper confidence bound for ``k`` successes in ``n`` trials."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    if k <= 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    lo, hi = k / n, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        log_p = math.log(mid)
        log_q = math.log(1.0 - mid)
        log_terms = [
            math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
            for j in range(k + 1)
        ]
        m = max(log_terms)
        cdf = math.exp(m) * sum(math.exp(t - m) for t in log_terms)
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return float(hi)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.clip(norms, 1e-8, None)


def _embed_window_set(scorer: Any, ws: Any, th: Any) -> tuple[np.ndarray, str]:
    """Extract frozen TriLens embeddings (Stage-2 ``z_fused`` or Stage-1 ``[z_conn || z_img]``) for ``ws``."""
    n = len(ws)
    _, z_conn = scorer.conn_logits_and_embed(ws)
    has_img = scorer.image is not None and ws.rasters is not None and ws.series is not None
    if has_img:
        _, z_img = scorer.image_logits_and_embed(ws.rasters, ws.series)
        assert z_img is not None
    else:
        z_img = np.zeros((n, scorer.cfg.traffic_image.d_embed), dtype=np.float32)

    if scorer.fusion is not None:
        raw_strs = (
            [list(x or []) for x in ws.meta["strings"].to_list()]
            if "strings" in ws.meta.columns
            else [[] for _ in range(n)]
        )
        if scorer.text is not None:
            q_text, _, z_text = scorer.string_scores_and_embed(
                raw_strs,
                temperature=th.text_temperature,
                bias=th.text_bias,
                beta=th.beta_text,
            )
        else:
            q_text = np.full(n, np.nan, dtype=np.float64)
            text_dim = getattr(scorer, "text_embed_dim", scorer.cfg.fusion.text_dim)
            z_text = np.zeros((n, text_dim), dtype=np.float32)
        present = np.stack(
            [
                np.ones(n, dtype=bool),
                ~np.isnan(q_text),
                np.full(n, bool(has_img), dtype=bool),
            ],
            axis=1,
        )
        _, z_fused = scorer.fusion_logits_and_embed(z_conn, z_text, z_img, present)
        return _l2_normalize(z_fused.astype(np.float64)), "frozen_trilens_z_fused"

    concat = np.concatenate([z_conn, z_img], axis=1).astype(np.float64)
    return _l2_normalize(concat), "frozen_trilens_stage1_concat"


def _load_demo_synthetic_window(cfg: Config, target_wid: str) -> Any | None:
    """Resolve a synthetic demo ``window_id`` from ``samples/demo_synthetic/*`` into a 1-window WindowSet."""
    from trilens.data.dataset import window_set
    from trilens.data.samples import synthetic_inputs
    from trilens.data.windows import build_windows_with_images
    from trilens.data.zeek import read_zeek, split_rejects

    for d in synthetic_inputs(cfg):
        raw, _ = split_rejects(read_zeek(d, cfg.pipeline.max_input_bytes), d.name)
        if raw.height == 0:
            continue
        meta, events, imgs = build_windows_with_images(raw, cfg.data)
        wids = meta["window_id"].to_list()
        if target_wid not in wids:
            continue
        idx = wids.index(target_wid)
        sub_meta = meta[idx : idx + 1]
        sub_ev = events.filter(events["window_id"] == target_wid).sort("pos")
        return window_set(
            sub_meta,
            sub_ev,
            cfg.data.local_networks,
            np.zeros(1, dtype=np.int64),
            rasters=imgs.rasters[idx : idx + 1],
            series=imgs.series[idx : idx + 1],
            periodicity_peak=imgs.periodicity_peak[idx : idx + 1],
        )
    return None


def _extract_frozen_feedback_embeddings(
    cfg: Config,
    records: list[FeedbackRecord],
    *,
    seed: int,
    scorer: Any | None = None,
    val_ws: Any | None = None,
    n_anchors: int = 16,
) -> tuple[np.ndarray, np.ndarray, str, int, int, np.ndarray | None, np.ndarray | None]:
    """Extract real frozen TriLens embeddings for reservoir feedback windows plus benign validation anchors.

    Strictly reads ``val`` (and ``samples/demo_synthetic``) — NEVER reads ``report_test`` or ``sealed_test``.
    """
    from trilens.data.dataset import load_windows
    from trilens.monitoring.monitor import _slice_window_set
    from trilens.pipeline.triage import Scorer, load_thresholds

    th = load_thresholds(cfg.pipeline.thresholds_file)
    sc = scorer or Scorer(cfg)
    vws = val_ws or load_windows(cfg, ("val",), purpose="feedback_retrain_sim")

    val_wids = vws.meta["window_id"].to_list()
    wid_to_idx = {w: i for i, w in enumerate(val_wids)}
    val_groups = vws.meta["group"].to_list()

    matched_val_indices: list[int] = []
    matched_val_targets: list[float] = []
    demo_embeddings: list[np.ndarray] = []
    demo_targets: list[float] = []
    emb_source = "frozen_trilens_z_fused"

    for rec in records:
        y_val = _binary_target(rec)
        if y_val is None:
            continue
        wid = rec.window_id or ""
        if wid in wid_to_idx:
            matched_val_indices.append(wid_to_idx[wid])
            matched_val_targets.append(y_val)
        elif wid:
            dws = _load_demo_synthetic_window(cfg, wid)
            if dws is not None:
                emb_d, emb_source = _embed_window_set(sc, dws, th)
                demo_embeddings.append(emb_d)
                demo_targets.append(y_val)

    x_parts: list[np.ndarray] = []
    y_parts: list[float] = []
    matched_count = len(matched_val_indices) + len(demo_embeddings)

    if matched_val_indices:
        fb_ws = _slice_window_set(vws, matched_val_indices)
        emb_fb, emb_source = _embed_window_set(sc, fb_ws, th)
        x_parts.append(emb_fb)
        y_parts.extend(matched_val_targets)

    if demo_embeddings:
        x_parts.extend(demo_embeddings)
        y_parts.extend(demo_targets)

    # Mix disjoint benign validation anchors so bounded logistic head calibration preserves baseline calibration,
    # and carve out a disjoint held-out benign validation regression-gate set (never used to fit the head).
    used_idx = set(matched_val_indices)
    rng = np.random.default_rng(seed)
    benign_pool = [i for i, g in enumerate(val_groups) if g == "normal" and i not in used_idx]
    perm = rng.permutation(len(benign_pool)).tolist() if benign_pool else []
    n_anc_take = min(n_anchors, len(benign_pool))
    anchor_idx = [benign_pool[p] for p in perm[:n_anc_take]]
    gate_idx = [benign_pool[p] for p in perm[n_anc_take : min(n_anc_take + 200, len(benign_pool))]]
    if anchor_idx:
        anc_ws = _slice_window_set(vws, anchor_idx)
        emb_anc, emb_source = _embed_window_set(sc, anc_ws, th)
        x_parts.append(emb_anc)
        y_parts.extend([0.0] * len(anchor_idx))

    gate_emb: np.ndarray | None = None
    gate_base_escalated: np.ndarray | None = None
    if gate_idx:
        gate_ws = _slice_window_set(vws, gate_idx)
        gate_emb, _ = _embed_window_set(sc, gate_ws, th)
        if hasattr(sc, "score_windows"):
            scored_g = sc.score_windows(gate_ws, th)
            gate_base_escalated = np.asarray(scored_g["verdict"] != "normal", dtype=bool)
        else:
            gate_base_escalated = np.zeros(len(gate_idx), dtype=bool)

    if not x_parts:
        empty_dim = int(gate_emb.shape[1]) if (gate_emb is not None and gate_emb.ndim == 2) else 256
        return (
            np.zeros((0, empty_dim), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            emb_source,
            0,
            0,
            gate_emb,
            gate_base_escalated,
        )
    x_mat = np.concatenate(x_parts, axis=0)
    y_vec = np.asarray(y_parts, dtype=np.float64)
    return x_mat, y_vec, emb_source, matched_count, len(anchor_idx), gate_emb, gate_base_escalated


def _fit_bounded_logistic_weights(
    x: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 0.05,
    lr: float = 0.5,
    steps: int = 40,
) -> tuple[np.ndarray, float, float, float]:
    """Fit L2-regularized binary logistic head and return ``(weights, bias, loss_before, loss_after)``."""
    n, d = x.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0

    def _bce(weights: np.ndarray, bias: float) -> float:
        logits = np.clip(x @ weights + bias, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        return float(
            -np.mean(y * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-7, 1.0)))
        )

    loss_before = _bce(w, b)
    for _ in range(steps):
        logits = np.clip(x @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        err = (p - y) / max(n, 1)
        w -= lr * (x.T @ err + l2 * w)
        b -= lr * float(np.sum(err))
    loss_after = _bce(w, b)
    return w, b, loss_before, loss_after


def _fit_bounded_logistic_head(
    x: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 0.05,
    lr: float = 0.5,
    steps: int = 40,
) -> tuple[float, float]:
    """Deterministic L2-regularized binary logistic head fit over frozen embeddings ``x [N, D]``."""
    _, _, loss_before, loss_after = _fit_bounded_logistic_weights(x, y, l2=l2, lr=lr, steps=steps)
    return loss_before, loss_after


def _stratified_cv_logistic_head(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int = 3,
    seed: int = 7,
    l2: float = 0.05,
    lr: float = 0.5,
    steps: int = 40,
) -> dict[str, float | int | None]:
    """Stratified k-fold out-of-fold evaluation of the bounded logistic calibration head."""
    pos_idx = np.flatnonzero(y >= 0.5)
    neg_idx = np.flatnonzero(y < 0.5)
    eff_folds = min(n_splits, len(pos_idx), len(neg_idx))
    if eff_folds < 2:
        return {"cv_folds": 0, "cv_oof_loss_before": None, "cv_oof_loss_after": None, "cv_oof_accuracy": None}
    rng = np.random.default_rng(seed)
    pos_shuf = rng.permutation(pos_idx)
    neg_shuf = rng.permutation(neg_idx)
    fold_ids = np.zeros(len(y), dtype=np.int64)
    for idx_i, p_i in enumerate(pos_shuf):
        fold_ids[p_i] = idx_i % eff_folds
    for idx_i, n_i in enumerate(neg_shuf):
        fold_ids[n_i] = idx_i % eff_folds

    oof_probs = np.full(len(y), 0.5, dtype=np.float64)
    for f in range(eff_folds):
        tr_m = fold_ids != f
        va_m = fold_ids == f
        w_f, b_f, _, _ = _fit_bounded_logistic_weights(x[tr_m], y[tr_m], l2=l2, lr=lr, steps=steps)
        lg = np.clip(x[va_m] @ w_f + b_f, -20.0, 20.0)
        oof_probs[va_m] = 1.0 / (1.0 + np.exp(-lg))

    p0 = np.full(len(y), 0.5, dtype=np.float64)
    loss_before = float(-np.mean(y * np.log(p0) + (1.0 - y) * np.log(1.0 - p0)))
    loss_after = float(
        -np.mean(
            y * np.log(np.clip(oof_probs, 1e-7, 1.0))
            + (1.0 - y) * np.log(np.clip(1.0 - oof_probs, 1e-7, 1.0))
        )
    )
    acc = float(((oof_probs >= 0.5).astype(np.float64) == (y >= 0.5).astype(np.float64)).mean())
    return {
        "cv_folds": int(eff_folds),
        "cv_oof_loss_before": round(loss_before, 4),
        "cv_oof_loss_after": round(loss_after, 4),
        "cv_oof_accuracy": round(acc, 4),
    }


def simulate_retrain(
    cfg: Config,
    feedback_path: Path | None = None,
    out_path: Path | None = None,
    seed: int | None = None,
    *,
    scorer: Any | None = None,
    val_ws: Any | None = None,
) -> FeedbackRetrainReport:
    """Run a bounded non-mutating logistic calibration dry-run over real frozen TriLens embeddings.

    Reads ``outputs/feedback/feedback.jsonl`` (or committed ``outputs/feedback/sample_feedback.jsonl`` when absent),
    samples through the ``<= 400`` reservoir, verifies 10,000-item ledger compliance in memory, extracts actual
    frozen TriLens embeddings (never synthetic Gaussian blobs), and fits a bounded L2 logistic calibration head
    strictly in memory without modifying ``checkpoints/release/`` or ``outputs/ledger.json``.
    """
    sim_seed = cfg.seed if seed is None else seed
    fb_file = feedback_path or (cfg.paths.outputs / "feedback" / "feedback.jsonl")
    sample_file = cfg.paths.outputs / "feedback" / "sample_feedback.jsonl"
    if not sample_file.is_file():
        sample_file = Path("outputs/feedback/sample_feedback.jsonl")

    records = load_feedback(fb_file)
    source_used = fb_file.as_posix()
    used_demo = False
    if not records and feedback_path is None and sample_file.is_file():
        records = load_feedback(sample_file)
        source_used = sample_file.as_posix()
        used_demo = True
    if not records:
        raise ValueError(
            f"no valid feedback records found in {fb_file} or {sample_file}; "
            "log analyst feedback via `trilens feedback` or commit sample_feedback.jsonl"
        )

    cap = min(cfg.ledger.feedback_reservoir or 400, 400)
    reservoir = FeedbackReservoir(capacity=cap, seed=sim_seed)
    reservoir.extend(records)
    ids = reservoir.ledger_ids()

    # Check ledger compliance in an isolated in-memory Ledger instance (NEVER writes to outputs/ledger.json!)
    real_ledger_path = cfg.paths.outputs / "ledger.json"
    sim_ledger = Ledger(real_ledger_path, cfg.ledger)
    sim_ledger.items = {k: list(v) for k, v in sim_ledger.items.items()}
    pool = "feedback_reservoir" if "feedback_reservoir" in type(cfg.ledger).model_fields else "reserved"
    others = {i for p, v in sim_ledger.items.items() if p != pool for i in v}
    sim_total = len(others | set(ids))
    compliant = len(ids) <= cap and sim_total <= cfg.ledger.cap

    unresolved_excluded = sum(1 for rec in reservoir.items if _binary_target(rec) is None)

    # Extract actual frozen TriLens embeddings over reservoir records + benign val anchors
    has_real_artifacts = (
        (cfg.paths.processed / "windows.parquet").is_file()
        and (cfg.paths.checkpoints / "release" / "manifest.json").is_file()
        and cfg.pipeline.thresholds_file.is_file()
    )
    if has_real_artifacts or scorer is not None:
        (
            x_emb,
            y_bin,
            emb_source,
            matched_real,
            n_anchors,
            gate_emb,
            gate_base_escalated,
        ) = _extract_frozen_feedback_embeddings(
            cfg,
            reservoir.items,
            seed=sim_seed,
            scorer=scorer,
            val_ws=val_ws,
        )
        matched_targets = y_bin[:matched_real] if matched_real > 0 else np.zeros((0,), dtype=np.float64)
        matched_classes = len({int(val >= 0.5) for val in matched_targets.tolist()})
        if len(x_emb) > 0:
            w_fit, b_fit, loss_before, loss_after = _fit_bounded_logistic_weights(x_emb, y_bin)
            cv_stats = _stratified_cv_logistic_head(x_emb, y_bin, n_splits=3, seed=sim_seed)
            emb_dim = int(x_emb.shape[1])
        else:
            emb_dim = int(x_emb.shape[1]) if x_emb.ndim == 2 and x_emb.shape[1] > 0 else 256
            w_fit = np.zeros(emb_dim, dtype=np.float64)
            b_fit = 0.0
            loss_before = math.log(2.0)
            loss_after = math.log(2.0)
            cv_stats = {
                "cv_folds": 0,
                "cv_oof_loss_before": None,
                "cv_oof_loss_after": None,
                "cv_oof_accuracy": None,
            }

        gate_max_delta = 0.005  # <= +0.5% benign FPR regression gate before shadow promotion
        gate_evaluable = (
            gate_emb is not None
            and len(gate_emb) > 0
            and gate_base_escalated is not None
            and len(gate_base_escalated) == len(gate_emb)
        )
        if gate_evaluable:
            assert gate_emb is not None and gate_base_escalated is not None
            gate_logits = np.clip(gate_emb @ w_fit + b_fit, -20.0, 20.0)
            gate_probs = 1.0 / (1.0 + np.exp(-gate_logits))
            shadow_head_esc = gate_probs >= 0.5
            gate_after_esc = gate_base_escalated | shadow_head_esc
            # Apples-to-apples shadow pipeline comparison: frozen escalations vs union with shadow head,
            # so any new benign FP from the shadow head is always counted as a positive regression delta.
            gate_base_fpr: float | None = float(gate_base_escalated.mean())
            shadow_head_fpr: float | None = float(shadow_head_esc.mean())
            gate_after_fpr: float | None = float(gate_after_esc.mean())
            gate_delta: float | None = float(gate_after_fpr - gate_base_fpr)
            gate_n = int(len(gate_emb))
            n_benign_flipped_to_esc: int | None = int((~gate_base_escalated & gate_after_esc).sum())
            n_esc_flipped_to_benign: int | None = int((gate_base_escalated & ~gate_after_esc).sum())
            binom_ub: float | None = _one_sided_binomial_upper_bound(
                int(gate_after_esc.sum()), gate_n, alpha=0.05
            )
            raw_gate_ok = bool(gate_delta <= gate_max_delta + 1e-12)
        else:
            gate_base_fpr = None
            shadow_head_fpr = None
            gate_after_fpr = None
            gate_delta = None
            gate_n = 0
            n_benign_flipped_to_esc = None
            n_esc_flipped_to_benign = None
            binom_ub = None
            raw_gate_ok = False

        has_two_feedback_classes = matched_real >= 2 and matched_classes >= 2
        cv_evaluable = (
            cv_stats["cv_oof_loss_before"] is not None
            and cv_stats["cv_oof_loss_after"] is not None
            and int(cv_stats["cv_folds"] or 0) >= 2
        )
        sufficient_evidence = bool(has_two_feedback_classes and cv_evaluable and gate_evaluable)
        if not sufficient_evidence:
            promotion_status: PromotionStatus = "insufficient_evidence"
            cv_passed = False
            gate_passed = False
            shadow_allowed = False
        else:
            assert cv_stats["cv_oof_loss_after"] is not None and cv_stats["cv_oof_loss_before"] is not None
            cv_passed = bool(float(cv_stats["cv_oof_loss_after"]) < float(cv_stats["cv_oof_loss_before"]))
            gate_passed = raw_gate_ok
            shadow_allowed = bool(compliant and gate_passed and cv_passed)
            promotion_status = "approved" if shadow_allowed else "rejected"
    else:
        raise FileNotFoundError(
            "frozen TriLens checkpoints and processed validation windows are required for "
            "embedding-space feedback dry-run (run `just install` and `just prepare`)"
        )

    action_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for rec in reservoir.items:
        action_counts[rec.analyst_action] = action_counts.get(rec.analyst_action, 0) + 1
        lbl_key = rec.corrected_label or (rec.disposition or "unspecified")
        label_counts[lbl_key] = label_counts.get(lbl_key, 0) + 1

    report = FeedbackRetrainReport(
        git_sha=git_sha(),
        config_hash=config_hash(cfg),
        simulated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        feedback_source=source_used,
        feedback_records_seen=reservoir.seen,
        reservoir_capacity=cap,
        reservoir_selected=len(reservoir.items),
        used_synthetic_demo_records=used_demo,
        embedding_source=emb_source,
        embedding_dim=emb_dim,
        matched_real_windows=matched_real,
        matched_feedback_classes=matched_classes,
        unresolved_feedback_excluded=unresolved_excluded,
        anchor_benign_windows=n_anchors,
        simulated_ledger_total=sim_total,
        ledger_cap=cfg.ledger.cap,
        ledger_compliant=compliant,
        release_checkpoints_mutated=False,
        action_counts=action_counts,
        label_counts=label_counts,
        simulated_head_loss_before=round(loss_before, 4),
        simulated_head_loss_after=round(loss_after, 4),
        cv_folds=int(cv_stats["cv_folds"] or 0),
        cv_oof_loss_before=cv_stats["cv_oof_loss_before"],  # type: ignore[arg-type]
        cv_oof_loss_after=cv_stats["cv_oof_loss_after"],  # type: ignore[arg-type]
        cv_oof_accuracy=cv_stats["cv_oof_accuracy"],  # type: ignore[arg-type]
        cv_passed=cv_passed,
        cv_reference_note=CV_REFERENCE_NOTE,
        benign_fpr_gate_n_windows=gate_n,
        benign_fpr_before=round(gate_base_fpr, 4) if gate_base_fpr is not None else None,
        benign_fpr_after=round(gate_after_fpr, 4) if gate_after_fpr is not None else None,
        benign_fpr_delta=round(gate_delta, 4) if gate_delta is not None else None,
        shadow_head_benign_fpr=round(shadow_head_fpr, 4) if shadow_head_fpr is not None else None,
        n_benign_flipped_to_esc=n_benign_flipped_to_esc,
        n_esc_flipped_to_benign=n_esc_flipped_to_benign,
        one_sided_95_binomial_upper_bound=round(binom_ub, 4) if binom_ub is not None else None,
        benign_fpr_gate_max_delta=gate_max_delta,
        benign_fpr_gate_passed=gate_passed,
        shadow_promotion_allowed=shadow_allowed,
        promotion_status=promotion_status,
        note=(
            f"Bounded non-mutating dry-run [promotion_status={promotion_status}]: L2-regularized logistic calibration "
            f"head updated in memory over real frozen TriLens embeddings ({emb_source}, dim={emb_dim}, "
            f"{matched_real} matched feedback across {matched_classes} classes, {unresolved_excluded} unresolved "
            f"excluded, {n_anchors} benign val anchors); {cv_stats['cv_folds']}-fold stratified CV vs "
            f"{CV_REFERENCE_NOTE} (OOF loss {cv_stats['cv_oof_loss_before']}->{cv_stats['cv_oof_loss_after']}, "
            f"acc={cv_stats['cv_oof_accuracy']}, cv_passed={cv_passed}); disjoint benign-FPR regression gate "
            f"(n={gate_n}, base={round(gate_base_fpr, 4) if gate_base_fpr is not None else 'n/a'}, "
            f"shadow_combined={round(gate_after_fpr, 4) if gate_after_fpr is not None else 'n/a'}, "
            f"delta={round(gate_delta, 4) if gate_delta is not None else 'n/a'} <= +{gate_max_delta:.3f}, "
            f"flipped_to_esc={n_benign_flipped_to_esc}, flipped_to_benign={n_esc_flipped_to_benign}, "
            f"95%_binom_ub={round(binom_ub, 4) if binom_ub is not None else 'n/a'}, "
            f"gate_passed={gate_passed}); <=10,000 ledger cap; checkpoints/release/ and "
            "outputs/ledger.json were never mutated."
        ),
    )
    target = out_path or (cfg.paths.outputs / "feedback" / "retrain_simulation.json")
    write_json(target, report.model_dump())
    logger.bind(
        selected=report.reservoir_selected,
        matched_real=matched_real,
        embedding_source=emb_source,
        sim_ledger_total=report.simulated_ledger_total,
        compliant=report.ledger_compliant,
        loss_before=report.simulated_head_loss_before,
        loss_after=report.simulated_head_loss_after,
    ).info("feedback bounded embedding-space dry-run completed")
    return report
