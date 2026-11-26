"""Tri-modal scoring, pre-fusion split disagreement, open-world decision cascade, and LOFO threshold tuning.

Implements Spec §2.5, §2.7, §3.3, §5.3, and §5.4:
- Pre-fusion split disagreement: ``D_traffic`` between calibrated ``p^(conn)`` and ``p^(img)``; prior-adjusted
  ``D_text`` between ``q_tilde_text`` and ``q_traffic`` (strings escalate benign traffic; benign strings never
  suppress a traffic attack).
- Hard Abstention Override: ``tier0_rule -> tier1_filtered (with bypass guard) -> ood_knn -> views_disagree ->
  normal_above_theta -> attack_above_tau_m -> low_confidence``.
- Preserves Tier-0 ``family_hint`` on deterministic matches (never wipes known families to ``NO_FAMILY``).
- ``D-COST-V2`` primary scenario ``S1`` plus ``S0/S2/S3/S4`` sensitivity support.
- Non-fragile LOFO cluster-bootstrap threshold optimization keeping the 90th-percentile benign FPR <= budget.
"""

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from loguru import logger
from pydantic import Field, field_validator

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.data.fetch import sha256_file
from trilens.data.windows import event_feature_names
from trilens.evaluation.calibration import (
    fit_binary_calibration,
    fit_validated_calibrator,
    softmax,
)
from trilens.evaluation.lofo import host_hour_clusters
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import DecoupledFusionModule
from trilens.models.image import TrafficImageCNN
from trilens.models.ood import DeepKNN, energy_score, l2_normalize, stage1_concat_embeddings
from trilens.models.text import (
    MINILM_EMBED_DIM,
    MODERNBERT_EMBED_DIM,
    TEXT_EMBED_DIM,
    StringLRUCache,
    aggregate_window_text,
)
from trilens.models.tier1 import (
    Tier1MLP,
    detect_outbound_upload_nodns,
    extract_tier1_features,
    tier1_should_escalate,
)
from trilens.models.train import predict_conn, predict_image
from trilens.pipeline.rules import RuleSet, load_rules, match
from trilens.pipeline.verdict import Provenance
from trilens.utils.config import Config, CostScenario, EvalConfig, StrictModel, config_hash
from trilens.utils.provenance import ReleaseManifest, git_sha, stamp, write_json

NO_FAMILY = -1
OFF = 1.01  # a threshold above any probability or JSD in [0, 1]: disables that branch
PolicyName = Literal["full", "conn_only"]
_RELEASE_CONN_SHA256 = "2f84a7925724c99101908302391cd66de3d16981a2d60707f061beb28c73f93e"
# Exact validation-chosen 256-d Connection-only + kNN thresholds from fair_comparison.py (2.0% val FPR cap, 0 sealed reads).
_RELEASE_CONN_ONLY_THRESHOLDS: dict[str, object] = {
    "theta": 0.0,
    "tau_m": 0.9972577831885465,
    "lambda_ood": 0.2017981857061386,
    "require_normal_argmax": True,
}

# Asymmetric cost scenarios (Spec §5.3 — D-COST-V2).
COST_SCENARIOS: dict[str, dict[str, float]] = {
    "S1": {
        "missed_attack": 50.0,
        "benign_to_anomalous": 1.0,
        "benign_to_malicious": 3.0,
        "wrong_family_attack": 1.0,
        "attack_to_anomalous": 0.5,
    },
    "S0": {
        "missed_attack": 50.0,
        "benign_to_anomalous": 2.0,
        "benign_to_malicious": 1.0,
        "wrong_family_attack": 1.0,
        "attack_to_anomalous": 0.5,
    },
    "S2": {
        "missed_attack": 200.0,
        "benign_to_anomalous": 2.0,
        "benign_to_malicious": 3.0,
        "wrong_family_attack": 1.0,
        "attack_to_anomalous": 0.5,
    },
    "S3": {
        "missed_attack": 20.0,
        "benign_to_anomalous": 4.0,
        "benign_to_malicious": 5.0,
        "wrong_family_attack": 1.5,
        "attack_to_anomalous": 1.0,
    },
    "S4": {
        "missed_attack": 50.0,
        "benign_to_anomalous": 1.0,
        "benign_to_malicious": 3.0,
        "wrong_family_attack": 0.5,
        "attack_to_anomalous": 0.5,
    },
}


def _check_finite_nested(val: object) -> None:
    """Recursively reject NaN/Inf floats inside nested metadata dicts/lists."""
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("non-finite float in Thresholds metadata")
    elif isinstance(val, dict):
        for v in val.values():
            _check_finite_nested(v)
    elif isinstance(val, (list, tuple)):
        for item in val:
            _check_finite_nested(item)


class Thresholds(StrictModel):
    """configs/thresholds.json: chosen on validation/LOFO only, with calibration and bootstrap CI provenance."""

    temperature: float = Field(gt=0.0)
    theta: float = Field(ge=0.0, le=1.0)
    tau_m: float = Field(ge=0.0, le=1.01)
    tau_s: float = Field(ge=0.0, le=1.01)
    budget: float = Field(gt=0.0, lt=1.0)
    string_extra_budget: float = Field(ge=0.0, lt=1.0)
    validation: dict[str, float]
    provenance: dict[str, object]
    # v1.0.0 / v1.1.0 tri-modal open-world fields (defaults keep intermediate thresholds.json backward-compatible).
    gamma_t1: float = Field(default=0.0, ge=0.0, le=1.01)
    lambda_ood: float = Field(default=1e9, ge=0.0)
    delta_traffic: float = Field(default=OFF, ge=0.0, le=1.01)
    delta_text: float = Field(default=OFF, ge=0.0, le=1.01)
    tau_text_high: float = Field(default=OFF, ge=0.0, le=1.01)
    tau_text_high_space: Literal["raw", "prior_adjusted"] = "raw"
    require_normal_argmax: bool = True
    ood_space: Literal["stage1_concat", "fused"] = "stage1_concat"
    beta_text: float = Field(default=0.0, ge=0.0, le=5.0)
    pi_str: float = Field(default=0.5, gt=0.0, lt=1.0)
    pi_win: float = Field(default=0.15, gt=0.0, lt=1.0)
    text_temperature: float = Field(default=1.0, gt=0.0)
    text_bias: float = 0.0
    cost_scenario: str = "S1"
    calibrators: dict[str, dict[str, object]] = Field(default_factory=dict)
    threshold_cis: dict[str, list[float]] = Field(default_factory=dict)

    @field_validator("provenance", "calibrators")
    @classmethod
    def _reject_nonfinite_nested(cls, v: dict[str, object]) -> dict[str, object]:
        _check_finite_nested(v)
        return v


def load_thresholds(path: Path) -> Thresholds:
    """Read the validated thresholds file."""
    return Thresholds.model_validate_json(path.read_text(encoding="utf-8"))


def load_conn_only_thresholds(
    cfg: Config,
    base_th: Thresholds | None = None,
    *,
    fair_json_path: Path | None = None,
) -> Thresholds:
    """Load validation-chosen 256-d Connection-only + kNN thresholds without modifying ``configs/thresholds.json``.

    Reads ``outputs/eval/fair_fusion_and_switch.json`` when available (preferring explicit
    ``conn_only_policy_thresholds`` or 2.0%-cap model thresholds), falling back cleanly to the frozen v1.2.0
    release validation-selected operating point or ``configs/thresholds.json``.
    """
    base = base_th if base_th is not None else load_thresholds(cfg.pipeline.thresholds_file)
    fair_path = fair_json_path or (cfg.paths.outputs / "eval" / "fair_fusion_and_switch.json")
    chosen: dict[str, object] | None = None
    source_label = "thresholds_json_fallback"

    if fair_path.is_file():
        try:
            doc = json.loads(fair_path.read_text(encoding="utf-8"))
            top_block = doc.get("conn_only_policy_thresholds")
            if (
                isinstance(top_block, dict)
                and "theta" in top_block
                and "tau_m" in top_block
                and "lambda_ood" in top_block
            ):
                chosen = top_block
                source_label = f"{fair_path.as_posix()}#conn_only_policy_thresholds"
            else:
                cap_block = (doc.get("by_val_fpr_cap") or {}).get("2.0%") or {}
                for row in cap_block.get("models") or []:
                    if (
                        isinstance(row, dict)
                        and str(row.get("model", "")).startswith("Connection-only")
                        and "selected_theta" in row
                        and "selected_tau_m" in row
                        and "selected_lambda_ood" in row
                    ):
                        chosen = {
                            "theta": row["selected_theta"],
                            "tau_m": row["selected_tau_m"],
                            "lambda_ood": row["selected_lambda_ood"],
                            "require_normal_argmax": row.get(
                                "require_normal_argmax", base.require_normal_argmax
                            ),
                        }
                        source_label = f"{fair_path.as_posix()}#by_val_fpr_cap.2.0%"
                        break
        except (OSError, ValueError, TypeError) as exc:
            logger.bind(path=str(fair_path), error=f"{type(exc).__name__}: {exc}").warning(
                "failed to read conn_only thresholds from fair_fusion_and_switch.json; using fallback"
            )

    if chosen is None and base.provenance.get("conn_checkpoint_sha256") == _RELEASE_CONN_SHA256:
        chosen = _RELEASE_CONN_ONLY_THRESHOLDS
        source_label = "validated_fair_comparison_v120_release"

    updates: dict[str, object] = {
        "gamma_t1": 0.0,
        "delta_traffic": OFF,
        "delta_text": OFF,
        "tau_text_high": OFF,
        "ood_space": "fused",
        "provenance": {**base.provenance, "policy": "conn_only", "policy_thresholds_source": source_label},
    }
    if chosen is not None:
        lam_raw = chosen.get("lambda_ood")
        lam_val = float(lam_raw) if (lam_raw is not None and math.isfinite(float(lam_raw))) else 1e9
        updates["theta"] = float(chosen["theta"])
        updates["tau_m"] = float(chosen["tau_m"])
        updates["lambda_ood"] = lam_val
        if "require_normal_argmax" in chosen:
            updates["require_normal_argmax"] = bool(chosen["require_normal_argmax"])
    return base.model_copy(update=updates)


# ---------------------------------------------------------------- calibration & pre-fusion split disagreement


def prior_adjusted_logits(logits: np.ndarray, cal: dict[str, object] | None = None) -> np.ndarray:
    """Recover unshifted class logits ``z_adj = z + tau_la * log_prior`` (or ``- log(class_weights)``)."""
    z = np.asarray(logits, dtype=np.float64)
    if not cal:
        return z
    tau_la = float(cal.get("tau_la", 0.0))
    log_prior = cal.get("log_prior")
    class_weights = cal.get("class_weights")
    if tau_la > 0.0 and log_prior is not None:
        z = z + tau_la * np.asarray(log_prior, dtype=np.float64)[None, :]
    elif class_weights is not None:
        z = z - np.log(np.maximum(np.asarray(class_weights, dtype=np.float64), 1e-12))[None, :]
    return z


def apply_calibrated_logits(
    logits: np.ndarray, cal: dict[str, object] | None = None, temperature: float = 1.0
) -> np.ndarray:
    """Recover unshifted logits ``z_adj = z + tau_la * log_prior - log(w)`` then apply Bias+Temperature softmax."""
    z = prior_adjusted_logits(logits, cal)
    if not cal:
        return softmax(z, temperature)
    t_val = float(cal.get("temperature", temperature))
    bias = cal.get("bias")
    z = z / t_val
    if bias is not None:
        z = z + np.asarray(bias, dtype=np.float64)[None, :]
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float64)


def _kl_div(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-12, 1.0)
    q_c = np.clip(q, 1e-12, 1.0)
    return np.sum(np.where(p > 0.0, p_c * np.log(p_c / q_c), 0.0), axis=-1)


def jsd_binary(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Normalized binary Jensen-Shannon divergence ``JSD(Bern(p) || Bern(q)) / ln(2)`` in ``[0, 1]``."""
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    q_arr = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    p2 = np.stack([1.0 - p_arr, p_arr], axis=-1)
    q2 = np.stack([1.0 - q_arr, q_arr], axis=-1)
    m = 0.5 * (p2 + q2)
    jsd = 0.5 * (_kl_div(p2, m) + _kl_div(q2, m)) / np.log(2.0)
    return np.clip(jsd, 0.0, 1.0)


def jsd_categorical(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Normalized categorical Jensen-Shannon divergence ``JSD(p || q) / ln(2)`` in ``[0, 1]``."""
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    q_arr = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    p_arr = p_arr / np.maximum(p_arr.sum(axis=-1, keepdims=True), 1e-12)
    q_arr = q_arr / np.maximum(q_arr.sum(axis=-1, keepdims=True), 1e-12)
    m = 0.5 * (p_arr + q_arr)
    jsd = 0.5 * (_kl_div(p_arr, m) + _kl_div(q_arr, m)) / np.log(2.0)
    return np.clip(jsd, 0.0, 1.0)


def traffic_disagreement(p_conn: np.ndarray, p_img: np.ndarray) -> np.ndarray:
    """Pre-fusion same-prior traffic disagreement ``D_traffic`` between calibrated ``p^(conn)`` and ``p^(img)``.

    ``D_traffic(x) = max(JSD_bin(q_conn, q_img), JSD_cat(p_conn, p_img)) in [0, 1]`` where
    ``q_v = 1 - p^(v)(normal)`` (Spec §3.3).
    """
    q_conn = 1.0 - np.asarray(p_conn, dtype=np.float64)[:, 0]
    q_img = 1.0 - np.asarray(p_img, dtype=np.float64)[:, 0]
    return np.maximum(jsd_binary(q_conn, q_img), jsd_categorical(p_conn, p_img))


def prior_adjust_binary_prob(q_text: np.ndarray, pi_str: float, pi_win: float) -> np.ndarray:
    """Prior-shift adjust calibrated string score from ``strings val`` prior ``pi_str`` to window prior ``pi_win``."""
    if not (math.isfinite(float(pi_str)) and math.isfinite(float(pi_win))):
        raise ValueError(f"non-finite prior: pi_str={pi_str}, pi_win={pi_win}")
    p_str = float(np.clip(pi_str, 1e-7, 1.0 - 1e-7))
    p_win = float(np.clip(pi_win, 1e-7, 1.0 - 1e-7))
    q = np.asarray(q_text, dtype=np.float64)
    valid = ~np.isnan(q)
    out = np.full_like(q, np.nan, dtype=np.float64)
    if not valid.any():
        return out
    qc = np.clip(q[valid], 1e-7, 1.0 - 1e-7)
    logit_q = np.log(qc / (1.0 - qc))
    shift = np.log((p_win * (1.0 - p_str)) / ((1.0 - p_win) * p_str))
    adj = np.clip(logit_q + shift, -40.0, 40.0)
    out[valid] = 1.0 / (1.0 + np.exp(-adj))
    return out


def text_disagreement(
    q_text: np.ndarray,
    q_traffic: np.ndarray,
    pi_str: float = 0.5,
    pi_win: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Prior-adjusted cross-domain text disagreement ``D_text`` and adjusted ``q_tilde_text`` (Spec §3.3).

    Returns ``(D_text, q_tilde_text)`` with ``NaN`` wherever ``q_text`` is ``NaN`` (window has no strings).
    """
    q_tilde = prior_adjust_binary_prob(q_text, pi_str, pi_win)
    valid = ~np.isnan(q_tilde)
    d_text = np.full(len(q_tilde), np.nan, dtype=np.float64)
    if valid.any():
        d_text[valid] = jsd_binary(q_tilde[valid], np.asarray(q_traffic, dtype=np.float64)[valid])
    return d_text, q_tilde


def dissenting_view_for_window(
    d_traffic: float,
    delta_traffic: float,
    d_text: float | None,
    delta_text: float,
    q_conn: float,
    q_img: float | None,
    q_text_adj: float | None,
    q_traffic: float,
    *,
    tau_text_high: float = OFF,
    q_text_raw: float | None = None,
    tau_text_high_space: Literal["raw", "prior_adjusted"] = "raw",
) -> Literal["conn", "image", "strings"] | None:
    """Identify which unimodal view triggered ``views_disagree`` (for ``PerViewScores.dissenting_view``)."""
    if d_traffic >= delta_traffic and q_img is not None:
        return "image" if q_img >= q_conn else "conn"
    if (
        d_text is not None
        and not np.isnan(d_text)
        and d_text >= delta_text
        and q_text_adj is not None
        and q_text_adj > q_traffic
    ):
        return "strings"
    if tau_text_high < OFF:
        q_eff = q_text_raw if (tau_text_high_space == "raw" and q_text_raw is not None) else q_text_adj
        if q_eff is not None and not np.isnan(q_eff) and q_eff >= tau_text_high:
            return "strings"
    return None


# ---------------------------------------------------------------- rules & scorer helpers


def _is_scorable_ioc_string(text: str) -> bool:
    """Return True if a prefixed window string is an application-layer IOC eligible for Modality-2 text scoring.

    Excludes well-known benign non-IOC noise sources from Zeek logs:
    - ``[weird]`` transport/TCP state notices (already encoded in Modality-1 ``ConnTransformer`` via ``has_weird``),
    - Single-label unqualified ``[dns]`` queries with no dot (RFC 6762 local NetBIOS hostnames and Chromium random
      NXDOMAIN hijack-detection probes that cannot resolve to an external domain),
    - RFC 3596 / RFC 6762 reverse-DNS PTR lookups (``.in-addr.arpa``, ``.ip6.arpa``) and link-local mDNS (``.local``).
    """
    if text.startswith("[weird] "):
        return False
    if text.startswith("[dns] "):
        qname = text[6:].strip().strip(".").lower()
        if "." not in qname:
            return False
        if qname.endswith((".in-addr.arpa", ".ip6.arpa", ".local")):
            return False
    return True


def _filter_strings_for_text(rules: RuleSet, strings: list[str]) -> list[str]:
    """Strip ``A002`` string-view allowlisted patterns and non-IOC transport/single-label noise before text scoring."""
    kept: list[str] = list(strings)
    try:
        from trilens.pipeline import rules as rules_mod

        fn = getattr(rules_mod, "filter_allowlisted_strings", None)
        if fn is not None:
            res = fn(rules, strings)
            kept = list(res[0]) if isinstance(res, tuple) else list(res)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.bind(error=f"{type(exc).__name__}: {exc}").warning(
            "allowlist string filter failed; returning unfiltered strings"
        )
    return [s for s in kept if _is_scorable_ioc_string(s)]


def rule_family_hint(hits: list[str]) -> str | None:
    """Extract optional ``family_hint`` from encoded rule hits ``'{id}:{action}:{family_hint}'``."""
    if not hits:
        return None
    parts = hits[0].split(":")
    if len(parts) >= 3 and parts[2]:
        return parts[2]
    return None


class _CacheView(dict[str, float]):
    """Dict-compatible view over ``StringLRUCache`` so legacy ``scorer.cache`` callers keep working."""

    def __init__(self, lru: StringLRUCache) -> None:
        super().__init__()
        self._lru = lru

    def get(self, key: str, default: float = 0.0) -> float:  # type: ignore[override]
        """Return cached malicious probability for ``key``, or ``default`` when absent."""
        return self._lru.score_prob(key, default)

    def clear(self) -> None:
        """Clear both the underlying LRU cache and dict view."""
        self._lru.clear()
        super().clear()

    def __len__(self) -> int:
        """Return number of strings currently stored in the LRU cache."""
        return len(self._lru)


def _slice_window_set(ws: WindowSet, indices: np.ndarray) -> WindowSet:
    """Slice ``ws`` to a subset of window indices for genuine Tier-1 compute short-circuiting."""
    idx_list = [int(i) for i in indices.tolist()]
    return WindowSet(
        meta=ws.meta[idx_list],
        events=[ws.events[i] for i in idx_list],
        context=np.ascontiguousarray(ws.context[idx_list], dtype=np.float32),
        y=np.ascontiguousarray(ws.y[idx_list], dtype=np.int64),
        rasters=np.ascontiguousarray(ws.rasters[idx_list], dtype=np.float32)
        if ws.rasters is not None
        else None,
        series=np.ascontiguousarray(ws.series[idx_list], dtype=np.float32) if ws.series is not None else None,
        periodicity_peak=(
            np.ascontiguousarray(ws.periodicity_peak[idx_list], dtype=np.float32)
            if ws.periodicity_peak is not None
            else None
        ),
    )


class Scorer:
    """Released tri-modal models (Tier1MLP, Conn, Image, Text+LRU, Fusion, Stage-1/Dual-Mode kNN) + Tier-0 rules."""

    def __init__(self, cfg: Config, with_text: bool = True, with_multimodal: bool = True) -> None:
        """Load release checkpoints listed in checkpoints/release/manifest.json, verifying every sha256."""
        rel = cfg.paths.checkpoints / "release"
        manifest = ReleaseManifest.model_validate_json((rel / "manifest.json").read_text(encoding="utf-8"))
        required = ("conn", "text") if with_text else ("conn",)
        for key in required:
            entry = getattr(manifest, key, None)
            if entry is None:
                raise RuntimeError(f"no released {key} model in {rel / 'manifest.json'} (run `just train`)")
            for f in entry.files:
                if sha256_file(rel / f.file) != f.sha256:
                    raise RuntimeError(f"release checkpoint {f.file} does not match its manifest hash")

        conn_file = next(f for f in manifest.conn.files if f.file.endswith(".safetensors"))
        self.conn, self.conn_meta = ConnTransformer.load(rel / conn_file.file)
        if self.conn_meta.features != event_feature_names() or self.conn_meta.classes != classes(cfg):
            raise RuntimeError(
                "released conn checkpoint was trained on a different feature set or label space"
            )
        self.conn_sha: str | None = conn_file.sha256

        default_backbone = getattr(getattr(cfg, "text", None), "production_backbone", "modernbert")
        self.text_backbone: Literal["minilm", "modernbert"] = (
            "minilm" if default_backbone == "minilm" else "modernbert"
        )
        self.text_embed_dim: int = (
            int(cfg.text.embed_dim)
            if hasattr(cfg, "text") and self.text_backbone == "minilm"
            else MODERNBERT_EMBED_DIM
        )
        self.text_sha: str | None = None
        self.text = self.tok = None
        if with_text and manifest.text is not None:
            from trilens.models.text import MiniLMTextClassifier, load_lora, load_tokenizer

            adapter_f = next(
                (f for f in manifest.text.files if f.file.endswith("adapter_model.safetensors")), None
            )
            if adapter_f is not None:
                self.tok = load_tokenizer(cfg.finetune.base_dir)
                self.text = load_lora(cfg.finetune, rel / "text")
                self.text_sha = adapter_f.sha256
                self.text_backbone = "modernbert"
                self.text_embed_dim = MODERNBERT_EMBED_DIM
            else:
                sf = next(f for f in manifest.text.files if f.file.endswith(".safetensors"))
                minilm_dir = cfg.text.model_dir if hasattr(cfg, "text") else cfg.retrieval.model_dir
                self.tok = load_tokenizer(minilm_dir)
                self.text, _ = MiniLMTextClassifier.load_with_meta(minilm_dir, rel / sf.file)
                self.text_sha = sf.sha256
                self.text_backbone = "minilm"
                self.text_embed_dim = int(self.text.embed_dim)

        self.tier1: Tier1MLP | None = None
        self.tier1_sha: str | None = None
        self.image: TrafficImageCNN | None = None
        self.image_meta = None
        self.image_sha: str | None = None
        self.fusion: DecoupledFusionModule | None = None
        self.fusion_meta = None
        self.fusion_sha: str | None = None
        self.knn: DeepKNN | None = None

        if with_multimodal:
            for key in ("tier1", "image", "fusion"):
                entry = getattr(manifest, key, None)
                if entry is None:
                    continue
                for f in entry.files:
                    if sha256_file(rel / f.file) != f.sha256:
                        raise RuntimeError(f"release checkpoint {f.file} does not match its manifest hash")
                sf = next((f for f in entry.files if f.file.endswith(".safetensors")), None)
                if key == "tier1" and sf is not None:
                    self.tier1, _ = Tier1MLP.load(rel / sf.file)
                    self.tier1_sha = sf.sha256
                elif key == "image" and sf is not None:
                    self.image, self.image_meta = TrafficImageCNN.load(rel / sf.file)
                    self.image_sha = sf.sha256
                elif key == "fusion" and sf is not None:
                    self.fusion, self.fusion_meta = DecoupledFusionModule.load(rel / sf.file)
                    self.fusion_sha = sf.sha256
                    knn_f = next((f for f in entry.files if f.file.endswith(".npz")), None)
                    if knn_f is not None and (rel / knn_f.file).exists():
                        self.knn = DeepKNN.load(rel / knn_f.file)

        self.cfg = cfg
        self.rules: RuleSet = load_rules()
        self.lru_cache = StringLRUCache()
        self.cache: dict[str, float] = _CacheView(self.lru_cache)
        self._conn_knn_cache: DeepKNN | None = None

    def conn_only_knn(self) -> DeepKNN | None:
        """Derive the exact 256-d Connection-only ``DeepKNN`` bank from the released ``stage1_concat`` bank."""
        cached = getattr(self, "_conn_knn_cache", None)
        if cached is not None:
            return cached
        if self.knn is None or self.knn.bank is None:
            return None
        if (
            self.knn.space == "stage1_concat"
            and self.knn.bank.shape[1] >= 2
            and self.knn.bank.shape[1] % 2 == 0
        ):
            half = self.knn.bank.shape[1] // 2
            n_nat = int(getattr(self.knn, "n_native", 0)) or len(self.knn.bank)
            conn_bank = l2_normalize(self.knn.bank[:n_nat, :half])
            derived = DeepKNN(k=self.knn.k, metric=self.knn.metric, agg=self.knn.agg, space="fused").fit(
                conn_bank
            )
            self._conn_knn_cache = derived
            return derived
        return self.knn

    def conn_only_ood_distances(self, z_conn: np.ndarray) -> np.ndarray:
        """256-d Connection-only cosine kNN OOD distances ``[N]`` matching ``fair_comparison.py``."""
        knn_c = self.conn_only_knn()
        if knn_c is None:
            return np.zeros(len(z_conn), dtype=np.float32)
        return knn_c.score(l2_normalize(z_conn))

    def _active_text_max_length(self) -> int:
        """Max token length for active text backbone (respecting efficiency max_len overrides)."""
        if getattr(self, "text_backbone", "modernbert") == "minilm" and hasattr(self.cfg, "text"):
            return int(min(self.cfg.text.max_length, self.cfg.finetune.max_length))
        return int(self.cfg.finetune.max_length)

    def tier1_scores(self, ws: WindowSet, periodicity_peak: np.ndarray | None = None) -> np.ndarray:
        """Tier1MLP escalation probabilities ``[N]`` in ``[0, 1]`` (all 1.0 when Tier-1 is not loaded)."""
        if self.tier1 is None:
            return np.ones(len(ws), dtype=np.float32)
        if periodicity_peak is None and "periodicity_peak" in ws.meta.columns:
            periodicity_peak = ws.meta["periodicity_peak"].to_numpy().astype(np.float32)
        feats = extract_tier1_features(ws.events, ws.context, periodicity_peak)
        with torch.inference_mode():
            logits = self.tier1(torch.from_numpy(feats))
            return torch.sigmoid(logits).cpu().numpy().astype(np.float32)

    def conn_logits(self, ws: WindowSet) -> np.ndarray:
        """Uncalibrated Stage-1 conn class logits per window."""
        return predict_conn(self.conn, ws)

    def conn_logits_and_embed(self, ws: WindowSet) -> tuple[np.ndarray, np.ndarray]:
        """Stage-1 conn ``(logits [N, C], z_conn [N, D])`` in one pass."""
        return predict_conn(self.conn, ws, return_both=True)

    def image_logits_and_embed(
        self,
        rasters: np.ndarray,
        series: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Stage-1 Dual-Branch TrafficImageCNN ``(logits [N, C], z_img [N, D])`` (or ``(None, None)``)."""
        if self.image is None:
            return None, None
        return predict_image(self.image, rasters, series, return_both=True)

    def string_scores_and_embed(
        self,
        per_window: list[list[str]],
        temperature: float = 1.0,
        bias: float = 0.0,
        beta: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score non-allowlisted window strings via LRU cache -> ``(q_text [N], l_win [N], z_text_raw [N, D])``."""
        from trilens.models.text import score_and_embed_strings

        dim = int(
            getattr(self, "text_embed_dim", MINILM_EMBED_DIM if hasattr(self.cfg, "text") else TEXT_EMBED_DIM)
        )
        filtered = [_filter_strings_for_text(self.rules, ss) for ss in per_window]
        if self.text is None or self.tok is None:
            n = len(per_window)
            return (
                np.full(n, np.nan, dtype=np.float64),
                np.full(n, np.nan, dtype=np.float64),
                np.zeros((n, dim), dtype=np.float32),
            )

        todo = sorted({s for ss in filtered for s in ss if s not in self.lru_cache})
        if todo:
            logger.bind(strings=len(todo)).info("scoring new strings")
            raw_lg, embs = score_and_embed_strings(self.text, self.tok, todo, self._active_text_max_length())
            dim = int(embs.shape[1]) if embs.ndim == 2 and embs.shape[0] > 0 else dim
            for s, lg, emb in zip(todo, raw_lg, embs, strict=True):
                self.lru_cache.put(s, float(lg), emb)

        q_out = np.full(len(per_window), np.nan, dtype=np.float64)
        l_out = np.full(len(per_window), np.nan, dtype=np.float64)
        z_out = np.zeros((len(per_window), dim), dtype=np.float32)
        for i, ss in enumerate(filtered):
            if not ss:
                continue
            lgs = []
            embs_i = []
            for s in ss:
                entry = self.lru_cache.get(s)
                if entry is not None:
                    lgs.append(entry[0])
                    embs_i.append(entry[1])
            if lgs:
                q_i, l_i, z_i = aggregate_window_text(
                    np.array(lgs, dtype=np.float32),
                    np.stack(embs_i, axis=0),
                    temperature=temperature,
                    bias=bias,
                    beta=beta,
                    embed_dim=dim,
                )
                q_out[i], l_out[i], z_out[i] = q_i, l_i, z_i
        return q_out, l_out, z_out

    def string_scores(self, per_window: list[list[str]]) -> np.ndarray:
        """Calibrated-ready window string score ``q_text`` (NaN when the window has no non-allowlisted strings)."""
        q_out, _, _ = self.string_scores_and_embed(per_window)
        return q_out

    def fusion_logits_and_embed(
        self,
        z_conn: np.ndarray,
        z_text_raw: np.ndarray,
        z_img: np.ndarray,
        present: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stage-2 DecoupledFusionModule ``(logits_fused [N, C], z_fused [N, D])``."""
        if self.fusion is None:
            raise RuntimeError("no released fusion checkpoint loaded")
        with torch.inference_mode():
            lg, zf = self.fusion(
                torch.from_numpy(np.ascontiguousarray(z_conn, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(z_text_raw, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(z_img, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(present, dtype=bool)),
            )
            return lg.cpu().numpy(), zf.cpu().numpy()

    def ood_distances(
        self,
        z_fused: np.ndarray,
        *,
        z_conn: np.ndarray | None = None,
        z_img: np.ndarray | None = None,
        n_events: np.ndarray | None = None,
    ) -> np.ndarray:
        """Deep kNN OOD distances ``[N]`` (Stage-1 ``[z_conn || z_img]`` when bank space is ``stage1_concat``)."""
        if self.knn is None:
            return np.zeros(len(z_fused), dtype=np.float32)
        if self.knn.space == "stage1_concat" and z_conn is not None:
            zi = (
                z_img
                if z_img is not None
                else np.zeros((len(z_conn), self.cfg.traffic_image.d_embed), dtype=np.float32)
            )
            return self.knn.score(stage1_concat_embeddings(z_conn, zi), n_events=n_events)
        return self.knn.score(z_fused)

    def score_windows(
        self,
        ws: WindowSet,
        th: Thresholds,
        *,
        filtered_strings: list[list[str]] | None = None,
        benign_string_cache: set[str] | None = None,
        use_tier0: bool = True,
        use_tier1: bool = True,
        use_image: bool = True,
        use_text: bool = True,
        use_disagreement: bool = True,
        policy: PolicyName = "full",
        per_window_timing: bool = False,
    ) -> dict[str, object]:
        """Run tiered tri-modal (or ``conn_only``) scoring with Tier-1 short-circuiting & truthful score origins."""
        import inspect

        n = len(ws)
        names = classes(self.cfg)
        n_cls = len(names)
        raw_strs = (
            [list(x or []) for x in ws.meta["strings"].to_list()]
            if "strings" in ws.meta.columns
            else [[] for _ in range(n)]
        )
        f_strs = (
            filtered_strings
            if filtered_strings is not None
            else [_filter_strings_for_text(self.rules, s) for s in raw_strs]
        )
        t_rule0 = time.perf_counter()
        rules = self.rule_hits(ws) if use_tier0 else [[] for _ in range(n)]
        rule_ms_each = ((time.perf_counter() - t_rule0) * 1000.0) / max(n, 1)
        timing_ms = np.full(n, rule_ms_each, dtype=np.float64)

        # Runnable recommended Connection-only + 256-d Deep kNN policy (skips Tier-1 fast-exit, Image, Text, Fusion).
        if policy == "conn_only":
            conn_cal = th.calibrators.get("conn")
            conn_probs = np.zeros((n, n_cls), dtype=np.float64)
            ood_knn = np.zeros(n, dtype=np.float64)
            ood_en = np.zeros(n, dtype=np.float64)
            has_knn = self.conn_only_knn() is not None
            t_conn = float(conn_cal["temperature"]) if conn_cal else th.temperature

            def _score_conn_slice(ws_s: WindowSet, idxs: np.ndarray) -> None:
                c_lg, z_c = self.conn_logits_and_embed(ws_s)
                conn_probs[idxs] = apply_calibrated_logits(c_lg, conn_cal, th.temperature)
                if has_knn:
                    ood_knn[idxs] = self.conn_only_ood_distances(z_c).astype(np.float64)
                ood_en[idxs] = energy_score(prior_adjusted_logits(c_lg, conn_cal), t_conn).astype(np.float64)

            if n > 0:
                if per_window_timing and n > 1:
                    for i in range(n):
                        t0_w = time.perf_counter()
                        idx_arr = np.array([i], dtype=np.int64)
                        _score_conn_slice(_slice_window_set(ws, idx_arr), idx_arr)
                        timing_ms[i] = rule_ms_each + (time.perf_counter() - t0_w) * 1000.0
                else:
                    t0_b = time.perf_counter()
                    _score_conn_slice(ws, np.arange(n, dtype=np.int64))
                    timing_ms[:] = rule_ms_each + ((time.perf_counter() - t0_b) * 1000.0) / max(n, 1)

            q_text = np.full(n, np.nan, dtype=np.float64)
            d_tr_eff = np.zeros(n, dtype=np.float64)
            d_tx_eff = np.full(n, np.nan, dtype=np.float64)
            d_score = np.zeros(n, dtype=np.float64)
            dissenting = np.full(n, None, dtype=object)
            t1_filtered = np.zeros(n, dtype=bool)
            t1_trigger = np.full(n, None, dtype=object)
            req_argmax = bool(getattr(th, "require_normal_argmax", True))
            verdict, reason, family_idx = decide(
                conn_probs,
                q_text,
                rules,
                th.theta,
                th.tau_m,
                OFF,
                ood_distance=ood_knn if has_knn else None,
                lambda_ood=th.lambda_ood if has_knn else float("inf"),
                require_normal_argmax=req_argmax,
                tier1_filtered=None,
                class_names=names,
            )
            tier_reached = np.full(n, 2, dtype=np.int64)
            score_origin = np.empty(n, dtype=object)
            routing_reason = np.empty(n, dtype=object)
            tier2_skipped = np.zeros(n, dtype=bool)
            for i in range(n):
                if str(reason[i]) == "tier0_rule":
                    tier_reached[i] = 0
                    score_origin[i] = "tier0_rule"
                    routing_reason[i] = "tier0_deterministic_rule"
                elif str(verdict[i]) == "anomalous":
                    score_origin[i] = "abstention"
                    routing_reason[i] = "tier2_conn_only_policy"
                else:
                    score_origin[i] = "tier2_neural"
                    routing_reason[i] = "tier2_conn_only_policy"
            return {
                "fused_probs": conn_probs,
                "conn_probs": conn_probs,
                "image_probs": None,
                "string_scores": q_text,
                "rules": rules,
                "verdict": verdict,
                "reason": reason,
                "family_idx": family_idx,
                "ood_knn": ood_knn,
                "ood_energy": ood_en,
                "tier_reached": tier_reached,
                "tier1_filtered": t1_filtered,
                "tier1_trigger": t1_trigger,
                "disagreement_traffic": d_tr_eff,
                "disagreement_text": d_tx_eff,
                "disagreement_score": d_score,
                "dissenting_view": dissenting,
                "score_origin": score_origin,
                "routing_reason": routing_reason,
                "tier2_skipped": tier2_skipped,
                "timing_ms": timing_ms,
            }

        peaks = (
            ws.periodicity_peak
            if ws.periodicity_peak is not None
            else (
                ws.meta["periodicity_peak"].fill_null(0.0).to_numpy().astype(np.float32)
                if "periodicity_peak" in ws.meta.columns
                else np.zeros(n, dtype=np.float32)
            )
        )
        outbound_nodns = detect_outbound_upload_nodns(ws.events)

        # Tier-1 fast screener + hard uncached-string, periodicity, & outbound-upload-without-DNS bypass guards.
        t1_probs = np.ones(n, dtype=np.float32)
        t1_filtered = np.zeros(n, dtype=bool)
        t1_trigger = np.full(n, None, dtype=object)
        t1_ms_each = 0.0
        if use_tier1 and self.tier1 is not None and th.gamma_t1 > 0.0:
            t0_t1 = time.perf_counter()
            t1_probs = self.tier1_scores(ws, peaks)
            esc, t1_trigger = tier1_should_escalate(
                t1_probs,
                th.gamma_t1,
                peaks,
                f_strs,
                benign_string_cache=benign_string_cache,
                periodicity_threshold=self.cfg.tier1.periodicity_bypass_threshold,
                outbound_upload_nodns=outbound_nodns,
            )
            t1_filtered = ~esc
            # Never short-circuit away a Tier-0 deterministic rule hit.
            for i, rh in enumerate(rules):
                if rh:
                    t1_filtered[i] = False
            t1_ms_each = ((time.perf_counter() - t0_t1) * 1000.0) / max(n, 1)
        timing_ms[:] = rule_ms_each + t1_ms_each

        # Pre-allocate full-batch outputs: Tier-1 filtered windows carry benign prior in fused_probs for decide()
        # while leaving per-encoder conn_probs & image_probs as NaN so skipped models never appear to have run!
        p_t1_atk = np.clip(t1_probs.astype(np.float64), 0.0, 0.5)
        benign_default = np.zeros((n, n_cls), dtype=np.float64)
        benign_default[:, 0] = 1.0 - p_t1_atk
        if n_cls > 1:
            benign_default[:, 1:] = p_t1_atk[:, None] / float(n_cls - 1)

        has_img = use_image and self.image is not None and ws.rasters is not None and ws.series is not None
        conn_probs = np.full((n, n_cls), np.nan, dtype=np.float64)
        image_probs: np.ndarray | None = np.full((n, n_cls), np.nan, dtype=np.float64) if has_img else None
        fused_probs = benign_default.copy()
        q_text = np.full(n, np.nan, dtype=np.float64)
        ood_knn = np.zeros(n, dtype=np.float64)
        ood_en = np.zeros(n, dtype=np.float64)
        d_tr = np.zeros(n, dtype=np.float64)
        q_traffic = p_t1_atk.copy()
        d_tx = np.full(n, np.nan, dtype=np.float64)
        q_tx_adj = np.full(n, np.nan, dtype=np.float64)

        _ood_params = inspect.signature(self.ood_distances).parameters
        text_dim = int(getattr(self, "text_embed_dim", TEXT_EMBED_DIM))

        def _run_tier2_indices(sub_idx: np.ndarray) -> None:
            ws_sub = ws if len(sub_idx) == n else _slice_window_set(ws, sub_idx)
            n_sub = len(sub_idx)

            # Stage-1 View 1: ConnTransformer (independent, pre-fusion).
            conn_lg_sub, z_conn_sub = self.conn_logits_and_embed(ws_sub)
            conn_cal = th.calibrators.get("conn")
            conn_probs_sub = apply_calibrated_logits(conn_lg_sub, conn_cal, th.temperature)
            conn_probs[sub_idx] = conn_probs_sub

            # Stage-1 View 3: Dual-Branch TrafficImageCNN (independent, pre-fusion).
            if has_img and ws_sub.rasters is not None and ws_sub.series is not None:
                img_lg_sub, z_img_sub = self.image_logits_and_embed(ws_sub.rasters, ws_sub.series)
                assert img_lg_sub is not None and z_img_sub is not None
                img_cal = th.calibrators.get("image")
                image_probs_sub: np.ndarray | None = apply_calibrated_logits(img_lg_sub, img_cal, 1.0)
                assert image_probs is not None
                image_probs[sub_idx] = image_probs_sub
            else:
                z_img_sub = np.zeros((n_sub, self.cfg.traffic_image.d_embed), dtype=np.float32)
                image_probs_sub = None

            # Stage-1 View 2: Fine-tuned MiniLM (or ModernBERT) via LRU cache (independent, pre-fusion).
            if use_text and self.text is not None:
                f_strs_sub = f_strs if n_sub == n else [f_strs[int(i)] for i in sub_idx]
                q_text_sub, _, z_text_sub = self.string_scores_and_embed(
                    f_strs_sub,
                    temperature=th.text_temperature,
                    bias=th.text_bias,
                    beta=th.beta_text,
                )
            else:
                q_text_sub = np.full(n_sub, np.nan, dtype=np.float64)
                z_text_sub = np.zeros((n_sub, text_dim), dtype=np.float32)
            q_text[sub_idx] = q_text_sub

            # Stage-2 Frozen-Encoder DecoupledFusionModule + Stage-1 [z_conn || z_img] Deep kNN OOD.
            n_ev_sub = np.array([len(e) for e in ws_sub.events], dtype=np.int64)
            _ood_extra = {"n_events": n_ev_sub} if "n_events" in _ood_params else {}
            if self.fusion is not None:
                present_sub = np.stack(
                    [
                        np.ones(n_sub, dtype=bool),
                        ~np.isnan(q_text_sub),
                        np.full(n_sub, bool(has_img), dtype=bool),
                    ],
                    axis=1,
                )
                fused_lg_sub, z_fused_sub = self.fusion_logits_and_embed(
                    z_conn_sub, z_text_sub, z_img_sub, present_sub
                )
                fus_cal = th.calibrators.get("fusion")
                fused_probs[sub_idx] = apply_calibrated_logits(fused_lg_sub, fus_cal, th.temperature)
                ood_knn[sub_idx] = self.ood_distances(
                    z_fused_sub,
                    z_conn=z_conn_sub,
                    z_img=z_img_sub if has_img else None,
                    **_ood_extra,
                ).astype(np.float64)
                ood_en[sub_idx] = energy_score(
                    prior_adjusted_logits(fused_lg_sub, fus_cal),
                    float(fus_cal["temperature"]) if fus_cal else th.temperature,
                ).astype(np.float64)
            else:
                fused_probs[sub_idx] = conn_probs_sub
                ood_knn[sub_idx] = self.ood_distances(
                    z_conn_sub,
                    z_conn=z_conn_sub,
                    z_img=z_img_sub if has_img else None,
                    **_ood_extra,
                ).astype(np.float64)
                ood_en[sub_idx] = energy_score(
                    prior_adjusted_logits(conn_lg_sub, conn_cal),
                    float(conn_cal["temperature"]) if conn_cal else th.temperature,
                ).astype(np.float64)

            # Pre-fusion split disagreement (strictly from Stage-1 calibrated probabilities!).
            if image_probs_sub is not None:
                d_tr[sub_idx] = traffic_disagreement(conn_probs_sub, image_probs_sub)
                q_tr_sub = 0.5 * ((1.0 - conn_probs_sub[:, 0]) + (1.0 - image_probs_sub[:, 0]))
            else:
                q_tr_sub = 1.0 - conn_probs_sub[:, 0]
            q_traffic[sub_idx] = q_tr_sub

            d_tx_sub, q_tx_adj_sub = text_disagreement(
                q_text_sub, q_tr_sub, pi_str=th.pi_str, pi_win=th.pi_win
            )
            d_tx[sub_idx] = d_tx_sub
            q_tx_adj[sub_idx] = q_tx_adj_sub

        # TRUE Tier-1 Compute Short-Circuiting: execute Tier-2 ONLY on ~t1_filtered indices!
        active_idx = np.flatnonzero(~t1_filtered)
        if len(active_idx) > 0:
            if per_window_timing and len(active_idx) > 1:
                for idx_i in active_idx:
                    t0_w = time.perf_counter()
                    _run_tier2_indices(np.array([int(idx_i)], dtype=np.int64))
                    timing_ms[int(idx_i)] = rule_ms_each + t1_ms_each + (time.perf_counter() - t0_w) * 1000.0
            else:
                t0_t2 = time.perf_counter()
                _run_tier2_indices(active_idx)
                t2_ms_each = ((time.perf_counter() - t0_t2) * 1000.0) / max(len(active_idx), 1)
                timing_ms[active_idx] = rule_ms_each + t1_ms_each + t2_ms_each

        d_tr_eff = d_tr if use_disagreement else np.zeros(n, dtype=np.float64)
        d_tx_eff = d_tx if use_disagreement else np.full(n, np.nan, dtype=np.float64)
        tau_tx_hi = th.tau_text_high if (use_text and use_disagreement) else OFF
        tau_tx_space: Literal["raw", "prior_adjusted"] = getattr(th, "tau_text_high_space", "raw")
        req_argmax = bool(getattr(th, "require_normal_argmax", True))

        verdict, reason, family_idx = decide(
            fused_probs,
            q_text,
            rules,
            th.theta,
            th.tau_m,
            th.tau_s,
            ood_distance=ood_knn if self.knn is not None else None,
            lambda_ood=th.lambda_ood if self.knn is not None else float("inf"),
            d_traffic=d_tr_eff if image_probs is not None else None,
            delta_traffic=th.delta_traffic if use_disagreement else OFF,
            d_text=d_tx_eff if use_disagreement and th.delta_text < OFF else None,
            delta_text=th.delta_text if use_disagreement else OFF,
            q_text_adj=q_tx_adj,
            q_traffic=q_traffic,
            tau_text_high=tau_tx_hi,
            tau_text_high_space=tau_tx_space,
            require_normal_argmax=req_argmax,
            tier1_filtered=t1_filtered,
            class_names=names,
        )

        d_score = np.maximum(d_tr_eff, np.nan_to_num(d_tx_eff, nan=0.0))
        dissenting = np.full(n, None, dtype=object)
        tier_reached = np.full(n, 2, dtype=np.int64)
        score_origin = np.empty(n, dtype=object)
        routing_reason = np.empty(n, dtype=object)
        tier2_skipped = np.zeros(n, dtype=bool)
        for i in range(n):
            r_str = str(reason[i])
            v_str = str(verdict[i])
            is_t1_skip = bool(t1_filtered[i]) or r_str == "tier1_filtered"
            if r_str == "tier0_rule":
                tier_reached[i] = 0
                score_origin[i] = "tier0_rule"
                routing_reason[i] = "tier0_deterministic_rule"
                tier2_skipped[i] = bool(t1_filtered[i])
            elif r_str == "tier1_filtered":
                tier_reached[i] = 1
                score_origin[i] = "tier1_screen"
                routing_reason[i] = "tier1_routine_fast_exit"
                tier2_skipped[i] = True
            elif v_str == "anomalous":
                score_origin[i] = "abstention"
                routing_reason[i] = f"tier2_abstention_{r_str}"
                tier2_skipped[i] = False
            else:
                score_origin[i] = "tier2_neural"
                routing_reason[i] = "tier2_full_neural"
                tier2_skipped[i] = False

            if not is_t1_skip and not np.isnan(conn_probs[i, 0]):
                img_q_i = (
                    None
                    if (image_probs is None or np.isnan(image_probs[i, 0]))
                    else float(1.0 - image_probs[i, 0])
                )
                dissenting[i] = dissenting_view_for_window(
                    float(d_tr_eff[i]),
                    th.delta_traffic,
                    None if np.isnan(d_tx_eff[i]) else float(d_tx_eff[i]),
                    th.delta_text,
                    float(1.0 - conn_probs[i, 0]),
                    img_q_i,
                    None if np.isnan(q_tx_adj[i]) else float(q_tx_adj[i]),
                    float(q_traffic[i]),
                    tau_text_high=tau_tx_hi,
                    q_text_raw=None if np.isnan(q_text[i]) else float(q_text[i]),
                    tau_text_high_space=tau_tx_space,
                )

        return {
            "fused_probs": fused_probs,
            "conn_probs": conn_probs,
            "image_probs": image_probs,
            "string_scores": q_text,
            "rules": rules,
            "verdict": verdict,
            "reason": reason,
            "family_idx": family_idx,
            "ood_knn": ood_knn,
            "ood_energy": ood_en,
            "tier_reached": tier_reached,
            "tier1_filtered": t1_filtered,
            "tier1_trigger": t1_trigger,
            "disagreement_traffic": d_tr_eff,
            "disagreement_text": d_tx_eff,
            "disagreement_score": d_score,
            "dissenting_view": dissenting,
            "score_origin": score_origin,
            "routing_reason": routing_reason,
            "tier2_skipped": tier2_skipped,
            "timing_ms": timing_ms,
        }

    def rule_hits(self, ws: WindowSet) -> list[list[str]]:
        """Tier-0 rule hits encoded as ``'{id}:{action}:{family_hint}'`` (allowlist rules sort first)."""
        out = []
        for strings, host in ws.meta.select("strings", "orig_h").iter_rows():
            hits = match(self.rules, list(strings or []), host)
            encoded = []
            for r in hits:
                hint = getattr(r, "family_hint", None) or ""
                encoded.append(f"{r.id}:{r.action}:{hint}" if hint else f"{r.id}:{r.action}")
            out.append(encoded)
        return out

    def provenance(self, thresholds_path: Path | None) -> Provenance:
        """Provenance block for verdicts (supports both v0.3 and v1.0 ``Provenance`` schemas)."""
        th_sha = text_sha256(thresholds_path) if thresholds_path and thresholds_path.exists() else None
        fields = set(Provenance.model_fields)
        kw: dict[str, object] = {
            "text_adapter_sha256": self.text_sha,
            "thresholds_sha256": th_sha,
            "config_hash": config_hash(self.cfg),
            "git_sha": git_sha(),
        }
        if "conn_sha256" in fields:
            kw["conn_sha256"] = self.conn_sha
            if "tier1_sha256" in fields:
                kw["tier1_sha256"] = getattr(self, "tier1_sha", None)
            if "image_sha256" in fields:
                kw["image_sha256"] = getattr(self, "image_sha", None)
            if "fusion_sha256" in fields:
                kw["fusion_sha256"] = getattr(self, "fusion_sha", None)
        else:
            kw["conn_checkpoint_sha256"] = self.conn_sha
        return Provenance(**kw)  # type: ignore[arg-type]


def text_sha256(path: Path) -> str:
    """sha256 of a text file as committed (LF, .gitattributes), also from a Windows-written CRLF working copy."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ---------------------------------------------------------------- open-world decision cascade


def decide(
    probs: np.ndarray,
    string_score: np.ndarray,
    rules: list[list[str]],
    theta: float,
    tau_m: float,
    tau_s: float,
    *,
    ood_distance: np.ndarray | None = None,
    lambda_ood: float = float("inf"),
    d_traffic: np.ndarray | None = None,
    delta_traffic: float = OFF,
    d_text: np.ndarray | None = None,
    delta_text: float = OFF,
    q_text_adj: np.ndarray | None = None,
    q_traffic: np.ndarray | None = None,
    tau_text_high: float = OFF,
    tau_text_high_space: Literal["raw", "prior_adjusted"] = "raw",
    require_normal_argmax: bool = True,
    tier1_filtered: np.ndarray | None = None,
    class_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open-world tri-modal decision cascade -> ``(verdict, reason, family index or NO_FAMILY)``.

    Priority order (Spec §5.4 + v1.1.0/v1.2.0 R2-H2 monotonicity):
    1. Tier-0 deterministic rules (preserving ``family_hint`` when present in ``class_names``).
    2. Tier-1 early exit (``tier1_filtered``; caller enforces uncached-string, periodicity & upload bypass guards).
    3. ``ood_distance >= lambda_ood`` -> ``anomalous`` (``ood_knn``) — overrides high ``P(normal)``!
    4. ``d_traffic >= delta_traffic`` -> ``anomalous`` (``views_disagree``).
    5. ``d_text >= delta_text`` AND ``q_text_adj > q_traffic`` -> ``anomalous`` (``views_disagree``).
    6. Monotonic high-confidence text override: calibrated raw ``string_score >= tau_text_high`` (when
       ``tau_text_high_space == "raw"``, v1.2.0 default) or ``q_text_adj >= tau_text_high`` prevents downgrade
       to ``normal``.
    7. ``P(normal) >= theta`` (AND ``argmax(P) == 0`` when ``require_normal_argmax``) -> ``normal_above_theta``.
    8. ``max_{c != 0} P(c) >= tau_m`` -> ``malicious`` (``attack_above_tau_m``).
    9. Else -> ``anomalous`` (``low_confidence``).
    """
    n = len(probs)
    p_normal, p_attack = probs[:, 0], probs[:, 1:].max(1)
    family = np.where(p_attack >= tau_m, 1 + probs[:, 1:].argmax(1), NO_FAMILY)
    benign = (
        (p_normal >= theta) & (probs.argmax(axis=1) == 0) if require_normal_argmax else (p_normal >= theta)
    )
    # Asymmetric Spec §3.3 guarantee: benign strings can NEVER suppress a Stage-1 traffic-detected attack!
    if q_traffic is not None:
        has_str = ~np.isnan(string_score)
        tr_p_normal = 1.0 - np.asarray(q_traffic, dtype=np.float64)
        benign = benign & ~(has_str & (tr_p_normal < min(float(theta), 0.5)))
    verdict = np.where(benign, "normal", np.where(family >= 0, "malicious", "anomalous")).astype(object)
    reason = np.where(
        benign,
        "normal_above_theta",
        np.where(family >= 0, "attack_above_tau_m", "low_confidence"),
    ).astype(object)

    # Legacy string-view branch (used when split D_text is not supplied, keeping test_decision.py 100% intact).
    if d_text is None:
        disagree_legacy = benign & (np.nan_to_num(string_score, nan=-1.0) >= tau_s)
        verdict[disagree_legacy], reason[disagree_legacy] = "anomalous", "views_disagree"
    else:
        # Prior-adjusted directional text disagreement: strings escalate benign traffic, never suppress attacks!
        valid_tx = ~np.isnan(d_text)
        tx_flag = valid_tx & (np.nan_to_num(d_text, nan=-1.0) >= delta_text)
        if q_text_adj is not None and q_traffic is not None:
            tx_flag = tx_flag & (np.nan_to_num(q_text_adj, nan=-1.0) > q_traffic)
        verdict[tx_flag], reason[tx_flag] = "anomalous", "views_disagree"

    # Monotonic high-confidence text override (v1.1.0 T2-5 / v1.2.0 raw-space fix for P2/R2-H2/A11):
    # a high-confidence malicious string can never be downgraded back to "normal" when traffic suspicion rises.
    if tau_text_high < OFF:
        if tau_text_high_space == "raw":
            q_eff = string_score
        else:
            q_eff = q_text_adj if q_text_adj is not None else string_score
        tx_hi = (
            (~np.isnan(q_eff))
            & (np.nan_to_num(q_eff, nan=-1.0) >= float(tau_text_high))
            & (verdict == "normal")
        )
        verdict[tx_hi], reason[tx_hi] = "anomalous", "views_disagree"

    # Pre-fusion traffic disagreement overrides normal/malicious.
    if d_traffic is not None:
        tr_flag = np.nan_to_num(d_traffic, nan=-1.0) >= delta_traffic
        verdict[tr_flag], reason[tr_flag] = "anomalous", "views_disagree"

    # Hard Abstention Override: Deep kNN OOD overrides normal_above_theta & wrong-family hallucinations!
    if ood_distance is not None and np.isfinite(lambda_ood):
        ood_flag = np.asarray(ood_distance, dtype=np.float64) >= float(lambda_ood)
        verdict[ood_flag], reason[ood_flag] = "anomalous", "ood_knn"

    family[verdict != "malicious"] = NO_FAMILY

    # Tier-1 early exit (already guarded against uncached strings, periodicity_peak > 0.35, & outbound upload).
    if tier1_filtered is not None:
        t1 = np.asarray(tier1_filtered, dtype=bool)
        verdict[t1], reason[t1], family[t1] = "normal", "tier1_filtered", NO_FAMILY

    # Tier-0 rules decide first (highest priority); preserve family_hint when present!
    name_to_idx = {name: idx for idx, name in enumerate(class_names)} if class_names else {}
    for i in range(n):
        hits = rules[i]
        if not hits:
            continue
        parts = hits[0].split(":")
        action = parts[1]
        hint = parts[2] if len(parts) >= 3 else ""
        verdict[i], reason[i] = action, "tier0_rule"
        if action == "malicious" and hint and hint in name_to_idx:
            family[i] = name_to_idx[hint]
        else:
            family[i] = NO_FAMILY
    return verdict, reason, family


def window_costs(
    costs: dict[str, float] | CostScenario,
    y: np.ndarray,
    verdict: np.ndarray,
    family: np.ndarray,
) -> np.ndarray:
    """Cost of each window's verdict under D-COST-V2 (``S1``/``S2``/``S3``/``S4``) or proposal literal ``S0``.

    Accepts either a ``CostScenario`` model or a dict containing either ``benign_to_malicious`` +
    ``wrong_family_attack`` (D-COST-V2) or legacy ``false_malicious`` (S0).
    """
    c = costs.model_dump() if isinstance(costs, CostScenario) else costs
    benign_mal = float(c.get("benign_to_malicious", c.get("false_malicious", 3.0)))
    wrong_fam_cost = float(c.get("wrong_family_attack", c.get("false_malicious", 1.0)))
    attack, benign = y != 0, y == 0
    wrong_family = (verdict == "malicious") & (family != NO_FAMILY) & (family != y)
    return (
        (attack & (verdict == "normal")) * float(c["missed_attack"])
        + (attack & (verdict == "anomalous")) * float(c["attack_to_anomalous"])
        + (benign & (verdict == "anomalous")) * float(c["benign_to_anomalous"])
        + (benign & (verdict == "malicious")) * benign_mal
        + (attack & wrong_family) * wrong_fam_cost
    )


def _largest_threshold(scores: np.ndarray, allowed: int) -> float:
    """Largest t with at most ``allowed`` of ``scores`` strictly below it."""
    s = np.sort(scores)
    if allowed <= 0:
        return float(s[0]) if len(s) else 0.0
    return float(s[allowed]) if allowed < len(s) else 1.0


def operating_point(
    probs: np.ndarray,
    y: np.ndarray,
    string_score: np.ndarray,
    rules: list[list[str]],
    budget: float,
    string_extra: float,
    ev: EvalConfig,
    costs: dict[str, float] | CostScenario | None = None,
    *,
    require_normal_argmax: bool = True,
) -> tuple[float, float, float]:
    """Choose ``(theta, tau_m, tau_s)`` on validation; single-view baseline & legacy operating-point selector."""
    cost_cfg = costs if costs is not None else ev.costs
    benign, n_benign = y == 0, int((y == 0).sum())
    rule_mal = np.array([bool(h) and h[0].split(":")[1] == "malicious" for h in rules], dtype=bool)
    non_norm_argmax = probs.argmax(1) != 0 if require_normal_argmax else np.zeros(len(y), dtype=bool)
    already_esc = rule_mal | non_norm_argmax
    allowed = int(np.floor((budget - string_extra) * n_benign)) - int((benign & already_esc).sum())
    if allowed < 0:
        logger.bind(already_escalated=int((benign & already_esc).sum()), n_benign=n_benign).warning(
            "Tier-0 rules + argmax!=normal alone exceed the benign escalation budget"
        )
    theta = _largest_threshold(probs[benign & ~already_esc, 0], allowed)
    cand = np.sort(string_score[benign & ~already_esc & (probs[:, 0] >= theta) & ~np.isnan(string_score)])[
        ::-1
    ]
    extra = int(np.floor(string_extra * n_benign))
    tau_s = float(np.nextafter(cand[extra], 2.0)) if extra < len(cand) else OFF
    escalated = ~rule_mal & (non_norm_argmax | (probs[:, 0] < theta))
    grid = np.unique(np.r_[probs[escalated, 1:].max(1), OFF])
    cost = [
        window_costs(
            cost_cfg,
            y,
            *decide(probs, string_score, rules, theta, t, tau_s, require_normal_argmax=require_normal_argmax)[
                ::2
            ],
        ).sum()
        for t in grid
    ]
    tau_m = float(grid[int(np.flatnonzero(np.isclose(cost, min(cost)))[-1])])  # ties -> name fewer families
    return theta, tau_m, min(tau_s, OFF)


def _cluster_fpr_quantile(
    escalated_benign: np.ndarray,
    clusters_benign: np.ndarray,
    quantile: float = 0.90,
    n_boot: int = 200,
    seed: int = 7,
) -> float:
    """Cluster-bootstrap upper quantile of benign false escalation rate (Spec §5.4)."""
    if len(escalated_benign) == 0:
        return 0.0
    uniq, inv = np.unique(clusters_benign, return_inverse=True)
    n_cl = len(uniq)
    if n_cl <= 1:
        return float(escalated_benign.mean())
    cl_sum = np.bincount(inv, weights=escalated_benign.astype(np.float64), minlength=n_cl)
    cl_cnt = np.bincount(inv, minlength=n_cl).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_cl, size=(n_boot, n_cl))
    rates = cl_sum[draws].sum(axis=1) / np.maximum(cl_cnt[draws].sum(axis=1), 1.0)
    return float(np.quantile(rates, quantile))


def _host_bootstrap_ood_floor(
    ood_benign: np.ndarray,
    clusters_benign: np.ndarray,
    *,
    quantile: float = 0.995,
    boot_q: float = 0.95,
    n_boot: int = 400,
    seed: int = 7,
) -> float:
    """95th-percentile host-cluster-bootstrap upper bound of the 99.5th benign OOD distance quantile."""
    if len(ood_benign) == 0:
        return 0.0
    hosts = np.array([str(c).split("|", 1)[0] for c in clusters_benign], dtype=object)
    uniq = np.unique(hosts)
    if len(uniq) <= 1:
        return float(np.quantile(ood_benign, quantile))
    host_to_idx = {h: np.flatnonzero(hosts == h) for h in uniq}
    rng = np.random.default_rng(seed + 37)
    draws = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([host_to_idx[h] for h in picked])
        draws[i] = float(np.quantile(ood_benign[idx], quantile))
    return float(np.quantile(draws, boot_q))


def optimize_thresholds_lofo(
    probs_fused: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    ood_distance: np.ndarray,
    d_traffic: np.ndarray,
    q_text_by_beta: dict[float, np.ndarray],
    q_traffic: np.ndarray,
    rules: list[list[str]],
    tier1_probs: np.ndarray | None = None,
    periodicity_peak: np.ndarray | None = None,
    window_strings: list[list[str]] | None = None,
    *,
    outbound_upload_nodns: np.ndarray | None = None,
    budget: float = 0.02,
    max_point_fpr: float | None = None,
    fpr_quantile: float = 0.90,
    pi_str: float = 0.5,
    pi_win: float = 0.15,
    tau_text_high_max_benign_fpr: float = 0.003,
    tau_text_high_space: Literal["raw", "prior_adjusted"] = "raw",
    tau_text_high_floor: float = 0.88,
    ood_host_bootstrap_quantile: float = 0.995,
    ood_host_bootstrap_upper: float = 0.93,
    max_theta: float | None = 0.55,
    require_normal_argmax: bool = True,
    costs: dict[str, float] | CostScenario | None = None,
    class_names: list[str] | None = None,
    min_known_recall_t1: float = 0.995,
    min_lofo_recall_t1: float = 0.990,
    seed: int = 7,
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Non-fragile LOFO cluster-bootstrap threshold optimizer minimizing S1 cost (Spec §5.4, v1.1/v1.2).

    Jointly tunes ``(gamma_t1, theta, tau_m, lambda_ood, delta_traffic, delta_text, tau_text_high, beta_text)``
    over the 5-fold LOFO out-of-fold validation pool subject to:
    - 90th-percentile host x hour cluster-bootstrap upper bound on benign false escalation <= ``budget`` (2.0%);
    - ``ood_host_bootstrap_upper`` host-cluster-bootstrap upper bound on the 99.5th benign OOD quantile as ``lambda_ood`` floor;
    - calibrated raw-space ``tau_text_high`` tuned on ``val`` benign FPR <= ``tau_text_high_max_benign_fpr``;
    and returns bootstrap 95% CIs bracketing every selected threshold.
    """
    cost_cfg = costs if costs is not None else COST_SCENARIOS["S1"]
    benign = y == 0
    known_atk = y > 0
    unknown = y == UNKNOWN
    any_atk = y != 0
    ben_clusters = clusters[benign]
    rule_mal = np.array([bool(h) and h[0].split(":")[1] == "malicious" for h in rules], dtype=bool)
    ben_free = benign & ~rule_mal

    # 1. Tier-1 gate gamma_t1 tuned conservatively on LOFO unseen attacks (with all 3 hard bypass guards).
    gamma_t1 = 0.0
    t1_filtered = np.zeros(len(y), dtype=bool)
    if tier1_probs is not None:
        peaks = periodicity_peak if periodicity_peak is not None else np.zeros(len(y), dtype=np.float32)
        wstrs = window_strings if window_strings is not None else [[] for _ in range(len(y))]
        # Conservative recall floor + 0.96x margin preserves benign skip above Tier-1's smoothing floor while guarding ransomware.
        eff_lofo_rec = max(float(min_lofo_recall_t1), 0.995)
        cand_g = np.unique(np.r_[0.0, np.quantile(tier1_probs[benign], np.linspace(0.02, 0.50, 49))])
        cand_g = cand_g[cand_g <= 0.08]
        raw_gamma = 0.0
        for g in cand_g:
            esc, _ = tier1_should_escalate(
                tier1_probs,
                float(g),
                peaks,
                wstrs,
                outbound_upload_nodns=outbound_upload_nodns,
            )
            kr = float(esc[known_atk].mean()) if known_atk.any() else 1.0
            ur = float(esc[unknown].mean()) if unknown.any() else 1.0
            if kr >= min_known_recall_t1 and ur >= eff_lofo_rec:
                raw_gamma = float(g)
        gamma_t1 = raw_gamma * 0.96
        esc_best, _ = tier1_should_escalate(
            tier1_probs,
            gamma_t1,
            peaks,
            wstrs,
            outbound_upload_nodns=outbound_upload_nodns,
        )
        t1_filtered = ~esc_best

    # 2. Candidate grids anchored on host-cluster-bootstrapped benign OOD quantiles (unseen-host robust!).
    ben_ood = ood_distance[ben_free]
    id_ood = ood_distance[y != UNKNOWN]
    ood_ben_cap = min(0.005, float(budget) * 0.25)
    ood_floor = (
        _host_bootstrap_ood_floor(
            ben_ood,
            clusters[ben_free],
            quantile=ood_host_bootstrap_quantile,
            boot_q=ood_host_bootstrap_upper,
            n_boot=400,
            seed=seed,
        )
        if len(ben_ood)
        else 0.0
    )
    lam_cands = {float("inf")}
    if len(ben_ood):
        lam_cands.add(ood_floor)
        for q in (0.990, 0.992, 0.994, 0.995, 0.996, 0.997, 0.998, 0.999):
            cand = float(np.quantile(ben_ood, q))
            if cand >= ood_floor - 1e-12 and float((ben_ood >= cand).mean()) <= ood_ben_cap:
                lam_cands.add(cand)
        lam_cands.add(float(np.nextafter(float(ben_ood.max()), float("inf"))))
    if len(id_ood):
        for q in (0.995, 0.999):
            cand = float(np.quantile(id_ood, q))
            if cand >= ood_floor - 1e-12 and (
                (not len(ben_ood)) or float((ben_ood >= cand).mean()) <= ood_ben_cap
            ):
                lam_cands.add(cand)
        lam_cands.add(float(np.nextafter(float(id_ood.max()), float("inf"))))
    lam_grid = sorted(lam_cands)

    # Require genuine cross-view disagreement (>= 0.25 TV distance) so benign calibration noise never fires views_disagree.
    ben_dtr = d_traffic[ben_free]
    dtr_raw = (
        {
            OFF,
            0.25,
            0.35,
            0.50,
            *(float(np.quantile(ben_dtr, q)) for q in (0.985, 0.990, 0.995, 0.998, 0.999)),
        }
        if len(ben_dtr)
        else {OFF}
    )
    if len(ben_dtr):
        dtr_raw.add(float(np.nextafter(float(ben_dtr.max()), float("inf"))))
    dtr_grid = sorted(v for v in dtr_raw if v >= 0.25)

    # Pick best beta_text + delta_text pair first using directional text disagreement on benign vs attack.
    # Require genuine cross-view text disagreement (>= 0.35 JSD), gentle beta <= 0.50, and tight benign FP <= 0.25%.
    best_beta = sorted(q_text_by_beta)[0] if q_text_by_beta else 0.0
    best_dtx = OFF
    best_tx_gain = -1.0
    dtx_ben_cap = min(0.0025, budget * 0.20)
    for beta, q_tx in sorted(q_text_by_beta.items()):
        if float(beta) > 0.50 + 1e-9:
            continue
        d_tx, q_adj = text_disagreement(q_tx, q_traffic, pi_str, pi_win)
        active = (~np.isnan(d_tx)) & (q_adj > q_traffic)
        ben_dtx = d_tx[ben_free & active]
        cands = [OFF]
        if len(ben_dtx):
            cands.extend(
                max(0.35, float(np.quantile(ben_dtx, q)))
                for q in (0.95, 0.98, 0.99, 0.995, 0.997, 0.998, 0.999)
            )
            cands.append(max(0.35, float(np.nextafter(float(ben_dtx.max()), float("inf")))))
        for dtx in sorted(set(cands)):
            flag = active & (np.nan_to_num(d_tx, nan=-1.0) >= dtx)
            ben_fp = float(flag[benign].mean()) if benign.any() else 0.0
            if ben_fp <= dtx_ben_cap:
                atk_rec = float(flag[any_atk].mean()) if any_atk.any() else 0.0
                if atk_rec > best_tx_gain or (atk_rec == best_tx_gain and dtx > best_dtx and dtx < OFF):
                    best_tx_gain, best_beta, best_dtx = atk_rec, float(beta), float(dtx)

    # Tune monotonic high-confidence text override tau_text_high on val benign windows for <= 0.3% benign FPR.
    # In v1.2.0 raw-space mode, search calibrated raw q_text cleanly (using beta_text length penalty if needed).
    def _tune_tau_for_beta(beta_val: float) -> float:
        q_tx_b = q_text_by_beta.get(beta_val, np.full(len(y), np.nan))
        _, q_adj_b = text_disagreement(q_tx_b, q_traffic, pi_str, pi_win)
        q_eff = q_tx_b if tau_text_high_space == "raw" else q_adj_b
        valid_q = ~np.isnan(q_eff)
        if not valid_q.any():
            return OFF
        if tau_text_high_space == "raw":
            grid_t = [
                t
                for t in (0.85, 0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98)
                if t >= float(tau_text_high_floor) - 1e-9
            ]
        else:
            grid_t = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]
        for t_cand in grid_t:
            hi_flag = valid_q & (np.nan_to_num(q_eff, nan=-1.0) >= t_cand)
            if float(hi_flag[benign].mean()) <= float(tau_text_high_max_benign_fpr):
                return float(t_cand)
        return OFF

    tau_text_high = OFF
    if tau_text_high_max_benign_fpr > 0.0 and benign.any():
        tau_text_high = _tune_tau_for_beta(best_beta)
        # If beta=0 required tau_text_high > 0.92, prefer a gentle length penalty (beta <= 0.5) that lowers
        # tau_text_high cleanly on multi-string benign windows without hurting single-IOC beacons/DGA, and re-fit delta_text.
        if tau_text_high > 0.92 and tau_text_high_space == "raw":
            for b_cand in sorted(q_text_by_beta):
                if b_cand <= best_beta or b_cand > 0.5 + 1e-9:
                    continue
                t_cand = _tune_tau_for_beta(float(b_cand))
                if t_cand < tau_text_high:
                    best_beta = float(b_cand)
                    tau_text_high = t_cand
                    # Re-fit delta_text consistently for the selected beta_text under the same tight benign FP cap.
                    q_tx_new = q_text_by_beta[best_beta]
                    d_tx_new, q_adj_new = text_disagreement(q_tx_new, q_traffic, pi_str, pi_win)
                    act_new = (~np.isnan(d_tx_new)) & (q_adj_new > q_traffic)
                    ben_dtx_new = d_tx_new[ben_free & act_new]
                    best_dtx = OFF
                    if len(ben_dtx_new):
                        cands_new = [OFF] + [
                            max(0.40, float(np.quantile(ben_dtx_new, q)))
                            for q in (0.95, 0.98, 0.99, 0.995, 0.997, 0.998, 0.999)
                        ]
                        cands_new.append(
                            max(0.40, float(np.nextafter(float(ben_dtx_new.max()), float("inf"))))
                        )
                        best_r_new = -1.0
                        for dtx_n in sorted(set(cands_new)):
                            fl_n = act_new & (np.nan_to_num(d_tx_new, nan=-1.0) >= dtx_n)
                            if float(fl_n[benign].mean()) <= dtx_ben_cap:
                                ar_n = float(fl_n[any_atk].mean()) if any_atk.any() else 0.0
                                if ar_n > best_r_new or (
                                    ar_n == best_r_new and dtx_n > best_dtx and dtx_n < OFF
                                ):
                                    best_r_new, best_dtx = ar_n, float(dtx_n)
                    if tau_text_high <= 0.90:
                        break

    q_tx_sel = q_text_by_beta.get(best_beta, np.full(len(y), np.nan))
    d_tx_sel, q_adj_sel = text_disagreement(q_tx_sel, q_traffic, pi_str, pi_win)

    # 3. Joint grid over (lambda_ood, delta_traffic, theta) obeying cluster-bootstrap & point benign FPR caps.
    # Sort theta high->low so ties keep a non-degenerate positive theta; cap theta cleanly when argmax==0 is enforced.
    ben_pn = probs_fused[ben_free, 0]
    th_cap = float(max_theta) if (require_normal_argmax and max_theta is not None) else 1.0
    raw_thetas = (
        {
            0.0,
            0.25,
            0.35,
            0.45,
            0.50,
            *(
                float(np.quantile(ben_pn, q))
                for q in (0.001, 0.003, 0.005, 0.008, 0.010, 0.013, 0.016, 0.020, 0.030, 0.050)
            ),
        }
        if len(ben_pn)
        else {0.5}
    )
    theta_grid = sorted((t for t in raw_thetas if t <= th_cap + 1e-9), reverse=True) or [0.5]
    tau_m_grid = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, OFF]

    def _search(pt_cap: float) -> tuple[bool, float, dict[str, float]]:
        b_cost = float("inf")
        b_params = {
            "gamma_t1": gamma_t1,
            "theta": theta_grid[0],
            "tau_m": 0.8,
            "lambda_ood": float("inf"),
            "delta_traffic": OFF,
            "delta_text": best_dtx,
            "tau_text_high": tau_text_high,
            "beta_text": best_beta,
        }
        feasible = False
        for lam in lam_grid:
            for dtr in dtr_grid:
                for th in theta_grid:
                    v_pre, _, _ = decide(
                        probs_fused,
                        q_tx_sel,
                        rules,
                        th,
                        OFF,
                        OFF,
                        ood_distance=ood_distance,
                        lambda_ood=lam,
                        d_traffic=d_traffic,
                        delta_traffic=dtr,
                        d_text=d_tx_sel,
                        delta_text=best_dtx,
                        q_text_adj=q_adj_sel,
                        q_traffic=q_traffic,
                        tau_text_high=tau_text_high,
                        tau_text_high_space=tau_text_high_space,
                        require_normal_argmax=require_normal_argmax,
                        tier1_filtered=t1_filtered,
                        class_names=class_names,
                    )
                    esc_ben = v_pre[benign] != "normal"
                    if float(esc_ben.mean()) > pt_cap:
                        continue
                    q_fpr = _cluster_fpr_quantile(
                        esc_ben, ben_clusters, quantile=fpr_quantile, n_boot=150, seed=seed
                    )
                    if q_fpr > budget:
                        continue
                    feasible = True
                    for tm in tau_m_grid:
                        v, _, fam = decide(
                            probs_fused,
                            q_tx_sel,
                            rules,
                            th,
                            tm,
                            OFF,
                            ood_distance=ood_distance,
                            lambda_ood=lam,
                            d_traffic=d_traffic,
                            delta_traffic=dtr,
                            d_text=d_tx_sel,
                            delta_text=best_dtx,
                            q_text_adj=q_adj_sel,
                            q_traffic=q_traffic,
                            tau_text_high=tau_text_high,
                            tau_text_high_space=tau_text_high_space,
                            require_normal_argmax=require_normal_argmax,
                            tier1_filtered=t1_filtered,
                            class_names=class_names,
                        )
                        c_val = float(window_costs(cost_cfg, y, v, fam).mean() * 1000.0)
                        cur_lam = float(b_params["lambda_ood"])
                        # Neyman-Pearson open-world guard: once a tighter lambda_ood (e.g. host-bootstrapped ood_floor)
                        # satisfies the cluster-bootstrap FPR cap, only loosen lambda_ood for a meaningful S1 gain (>= 1.0/1k).
                        need_margin = 1.0 if (np.isfinite(cur_lam) and float(lam) > cur_lam + 1e-12) else 1e-9
                        if c_val < b_cost - need_margin:
                            b_cost = c_val
                            b_params = {
                                "gamma_t1": gamma_t1,
                                "theta": float(th),
                                "tau_m": float(tm),
                                "lambda_ood": float(lam) if np.isfinite(lam) else 1e9,
                                "delta_traffic": float(dtr),
                                "delta_text": float(best_dtx),
                                "tau_text_high": float(tau_text_high),
                                "beta_text": float(best_beta),
                            }
        return feasible, b_cost, b_params

    eff_pt_cap = float(max_point_fpr) if max_point_fpr is not None else float(budget)
    found_feasible, _, best_params = _search(eff_pt_cap)
    if not found_feasible and eff_pt_cap < budget:
        found_feasible, _, best_params = _search(budget)

    # Conservative fallback if cluster-bootstrap upper bound was too tight for every grid point on tiny synthetic data.
    if not found_feasible:
        th_fb = _largest_threshold(ben_pn, max(0, int(np.floor(budget * benign.sum() * 0.5))))
        best_params["theta"] = float(th_fb)
        best_params["lambda_ood"] = 1e9
        best_params["delta_traffic"] = OFF

    # 4. Compute 95% cluster-bootstrap CIs around the EXACT selected operating quantiles of theta, lambda_ood, delta_traffic.
    rng = np.random.default_rng(seed + 101)
    uniq_cl = np.unique(ben_clusters)
    th_draws, lam_draws, dtr_draws = [], [], []
    if len(uniq_cl) > 1 and benign.any():
        pn_all_b = probs_fused[benign, 0]
        ood_all_b = ood_distance[benign]
        dtr_all_b = d_traffic[benign]
        q_th_sel = float(np.clip((pn_all_b < best_params["theta"]).mean(), 0.0, 1.0))
        q_lam_sel = (
            float(np.clip((ood_all_b < best_params["lambda_ood"]).mean(), 0.0, 1.0))
            if best_params["lambda_ood"] < 1e8
            else 1.0
        )
        q_dtr_sel = (
            float(np.clip((dtr_all_b < best_params["delta_traffic"]).mean(), 0.0, 1.0))
            if best_params["delta_traffic"] < OFF
            else 1.0
        )
        cl_to_idx = {c: np.flatnonzero(ben_clusters == c) for c in uniq_cl}
        for _ in range(200):
            picked = rng.choice(uniq_cl, size=len(uniq_cl), replace=True)
            idx = np.concatenate([cl_to_idx[c] for c in picked])
            th_draws.append(float(np.quantile(pn_all_b[idx], q_th_sel)))
            if best_params["lambda_ood"] < 1e8:
                lam_draws.append(float(np.quantile(ood_all_b[idx], q_lam_sel)))
            if best_params["delta_traffic"] < OFF:
                dtr_draws.append(float(np.quantile(dtr_all_b[idx], q_dtr_sel)))
    th_lo = (
        min(float(np.quantile(th_draws, 0.025)), best_params["theta"]) if th_draws else best_params["theta"]
    )
    th_hi = (
        max(float(np.quantile(th_draws, 0.975)), best_params["theta"]) if th_draws else best_params["theta"]
    )
    lam_lo = (
        min(float(np.quantile(lam_draws, 0.025)), best_params["lambda_ood"])
        if lam_draws
        else best_params["lambda_ood"]
    )
    lam_hi = (
        max(float(np.quantile(lam_draws, 0.975)), best_params["lambda_ood"])
        if lam_draws
        else best_params["lambda_ood"]
    )
    dtr_lo = (
        min(float(np.quantile(dtr_draws, 0.025)), best_params["delta_traffic"])
        if dtr_draws
        else best_params["delta_traffic"]
    )
    dtr_hi = (
        max(float(np.quantile(dtr_draws, 0.975)), best_params["delta_traffic"])
        if dtr_draws
        else best_params["delta_traffic"]
    )
    cis = {
        "theta": [float(th_lo), float(th_hi)],
        "lambda_ood": [float(lam_lo), float(lam_hi)],
        "delta_traffic": [float(dtr_lo), float(dtr_hi)],
    }
    return best_params, cis


def _fit_view_calibrator(
    cfg: Config,
    logits: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    meta: object | None,
) -> dict[str, object]:
    """Fit Role A's sign-verified 5-fold cluster-CV calibrator for one multi-class model."""
    known = y != UNKNOWN
    tau_la = float(getattr(meta, "tau_la", 0.0)) if meta is not None else 0.0
    log_prior = getattr(meta, "log_prior", None) if meta is not None else None
    class_weights = getattr(meta, "class_weights", None) if meta is not None else None
    if tau_la > 0.0:
        class_weights = None
    fit = fit_validated_calibrator(
        logits[known],
        y[known],
        clusters=clusters[known],
        log_prior=log_prior,
        tau_la=tau_la,
        class_weights=class_weights,
        l2_bias=cfg.calibration.l2_bias,
        cv_folds=cfg.calibration.cv_folds,
        ece_bins=cfg.calibration.ece_bins,
        max_ece_regression=cfg.calibration.max_ece_regression,
    )
    return fit.model_dump()


def select_thresholds(
    cfg: Config,
    out: Path | None = None,
    *,
    lofo_oof_path: Path | None = None,
) -> Thresholds:
    """Fit sign-verified calibrators & choose LOFO open-world thresholds on validation; write configs/thresholds.json."""
    import polars as pl

    pc = cfg.pipeline
    scorer = Scorer(cfg)
    va = load_windows(cfg, ("val",), purpose="thresholds")
    names = classes(cfg)
    clusters = host_hour_clusters(va.meta, cfg.data.window_seconds)
    primary_costs = cfg.cost_scenarios.get() if hasattr(cfg, "cost_scenarios") else cfg.evaluation.costs

    # 1. Fit sign-verified calibrators for each active view independently on val known classes.
    calibrators: dict[str, dict[str, object]] = {}
    conn_lg, z_conn = scorer.conn_logits_and_embed(va)
    calibrators["conn"] = _fit_view_calibrator(cfg, conn_lg, va.y, clusters, scorer.conn_meta)
    p_conn = apply_calibrated_logits(conn_lg, calibrators["conn"])

    has_img = scorer.image is not None and va.rasters is not None and va.series is not None
    if has_img:
        img_lg, z_img = scorer.image_logits_and_embed(va.rasters, va.series)
        assert img_lg is not None and z_img is not None
        calibrators["image"] = _fit_view_calibrator(cfg, img_lg, va.y, clusters, scorer.image_meta)
        p_img: np.ndarray | None = apply_calibrated_logits(img_lg, calibrators["image"])
    else:
        z_img = np.zeros((len(va), cfg.traffic_image.d_embed), dtype=np.float32)
        p_img = None

    # Binary text calibration on strings val (never TON_IoT windows!).
    text_t, text_b, pi_str = 1.0, 0.0, 0.5
    str_path = cfg.paths.processed / "strings.parquet"
    if scorer.text is not None and scorer.tok is not None and str_path.is_file():
        from trilens.models.text import score_and_embed_strings

        sva = pl.read_parquet(str_path).filter(pl.col("split") == "val").sort("id")
        if sva.height > 0:
            raw_lg_s, _ = score_and_embed_strings(
                scorer.text,
                scorer.tok,
                sva["text"].to_list(),
                scorer._active_text_max_length(),
            )
            sy = sva["label"].to_numpy()
            pi_str = float(np.clip(sy.mean(), 0.05, 0.95))
            bfit = fit_binary_calibration(
                raw_lg_s,
                sy,
                l2_bias=cfg.calibration.l2_bias,
                ece_bins=cfg.calibration.ece_bins,
                max_ece_regression=cfg.calibration.max_ece_regression,
            )
            text_t, text_b = bfit.temperature, bfit.bias
            calibrators["text"] = bfit.model_dump()

    raw_strs = [list(x or []) for x in va.meta["strings"].to_list()]
    f_strs = [_filter_strings_for_text(scorer.rules, ss) for ss in raw_strs]
    q_text_by_beta: dict[float, np.ndarray] = {}
    z_text_va = np.zeros((len(va), scorer.text_embed_dim), dtype=np.float32)
    for b_idx, beta in enumerate(pc.text_length_beta_grid):
        q_b, _, z_b = scorer.string_scores_and_embed(
            f_strs, temperature=text_t, bias=text_b, beta=float(beta)
        )
        q_text_by_beta[float(beta)] = q_b
        if b_idx == 0:
            z_text_va = z_b

    # Stage-2 fusion + Stage-1 [z_conn || z_img] Deep kNN calibration on val.
    n_ev_va = np.array([len(e) for e in va.events], dtype=np.int64)
    if scorer.fusion is not None:
        present = np.stack(
            [
                np.ones(len(va), dtype=bool),
                ~np.isnan(q_text_by_beta[float(pc.text_length_beta_grid[0])]),
                np.full(len(va), bool(has_img), dtype=bool),
            ],
            axis=1,
        )
        fus_lg, z_fus = scorer.fusion_logits_and_embed(z_conn, z_text_va, z_img, present)
        calibrators["fusion"] = _fit_view_calibrator(cfg, fus_lg, va.y, clusters, scorer.fusion_meta)
        p_fused = apply_calibrated_logits(fus_lg, calibrators["fusion"])
        ood_d = scorer.ood_distances(
            z_fus,
            z_conn=z_conn,
            z_img=z_img if has_img else None,
            n_events=n_ev_va,
        ).astype(np.float64)
        top_temp = float(calibrators["fusion"]["temperature"])
    else:
        p_fused = p_conn
        ood_d = scorer.ood_distances(
            z_conn,
            z_conn=z_conn,
            z_img=z_img if has_img else None,
            n_events=n_ev_va,
        ).astype(np.float64)
        top_temp = float(calibrators["conn"]["temperature"])

    d_tr = traffic_disagreement(p_conn, p_img) if p_img is not None else np.zeros(len(va), dtype=np.float64)
    q_traffic = (
        0.5 * ((1.0 - p_conn[:, 0]) + (1.0 - p_img[:, 0])) if p_img is not None else (1.0 - p_conn[:, 0])
    )
    pi_win = float(np.clip((va.y != 0).mean(), 0.02, 0.95))
    rules = scorer.rule_hits(va)
    peaks = va.periodicity_peak if va.periodicity_peak is not None else np.zeros(len(va), dtype=np.float32)
    outbound_va = detect_outbound_upload_nodns(va.events)
    t1_p = scorer.tier1_scores(va, peaks) if scorer.tier1 is not None else None
    req_argmax = bool(getattr(getattr(cfg, "triage", None), "require_normal_argmax", True))
    tau_tx_fpr = float(getattr(getattr(cfg, "triage", None), "tau_text_high_max_benign_fpr", 0.003))
    tau_tx_space: Literal["raw", "prior_adjusted"] = getattr(
        getattr(cfg, "triage", None),
        "tau_text_high_space",
        "raw",
    )
    tau_tx_floor = float(getattr(getattr(cfg, "triage", None), "tau_text_high", 0.90))
    target_pt_fpr = min(float(pc.benign_false_escalation_budget), 0.015)

    # 2. Match-seed LOFO OOF pool: prefer exact released seed's lofo_oof_seed{S}.npz (zero cross-seed transfer!).
    released_seed = int(getattr(scorer.conn_meta, "seed", cfg.seed))
    cand_oof = cfg.paths.outputs / "eval" / f"lofo_oof_seed{released_seed}.npz"
    fallback_oof = cfg.paths.outputs / "eval" / f"lofo_oof_seed{cfg.seed}.npz"
    oof_file = lofo_oof_path or (cand_oof if cand_oof.is_file() else fallback_oof)
    if oof_file.is_file() and scorer.fusion is not None:
        with np.load(oof_file, allow_pickle=False) as z:
            opt_probs = z["probs_fused"]
            opt_y = z["y"].astype(np.int64)
            opt_clusters = z["clusters"].astype(str)
            opt_ood = z["ood_distance"].astype(np.float64)
            opt_dtr = z["d_traffic"].astype(np.float64)
            opt_qtr = z["q_traffic"].astype(np.float64)
            if "rules_json" in z.files:
                opt_rules = [list(json.loads(str(s))) for s in z["rules_json"].tolist()]
            else:
                opt_rules = [[] for _ in range(len(opt_y))]
            opt_qtx = {
                float(b): z[f"q_text_b{i}"].astype(np.float64)
                for i, b in enumerate(pc.text_length_beta_grid)
                if f"q_text_b{i}" in z.files
            }
            if not opt_qtx:
                opt_qtx = {0.0: z["q_text"].astype(np.float64)}
            opt_t1 = z["tier1_probs"].astype(np.float32) if "tier1_probs" in z.files else None
            opt_peaks = z["periodicity_peak"].astype(np.float32) if "periodicity_peak" in z.files else None
            opt_outb = z["outbound_upload_nodns"].astype(bool) if "outbound_upload_nodns" in z.files else None
            opt_wstrs = (
                [list(json.loads(str(s))) for s in z["window_strings_json"].tolist()]
                if "window_strings_json" in z.files
                else None
            )
        # Anchor the full-val prefix [:len(va)] on the EXACT released Scorer outputs so benign FPR & CIs match 100%.
        n_va = len(va)
        if len(opt_y) >= n_va and np.array_equal(opt_y[:n_va], va.y):
            opt_probs = opt_probs.copy()
            opt_ood = opt_ood.copy()
            opt_dtr = opt_dtr.copy()
            opt_qtr = opt_qtr.copy()
            opt_probs[:n_va] = p_fused
            opt_ood[:n_va] = ood_d
            opt_dtr[:n_va] = d_tr
            opt_qtr[:n_va] = q_traffic
            for b_k, arr_b in q_text_by_beta.items():
                if b_k in opt_qtx:
                    opt_qtx[b_k] = opt_qtx[b_k].copy()
                    opt_qtx[b_k][:n_va] = arr_b
            if opt_t1 is not None and t1_p is not None:
                opt_t1 = opt_t1.copy()
                opt_t1[:n_va] = t1_p
        opt_params, cis = optimize_thresholds_lofo(
            opt_probs,
            opt_y,
            opt_clusters,
            opt_ood,
            opt_dtr,
            opt_qtx,
            opt_qtr,
            opt_rules,
            tier1_probs=opt_t1,
            periodicity_peak=opt_peaks,
            window_strings=opt_wstrs,
            outbound_upload_nodns=opt_outb,
            budget=pc.benign_false_escalation_budget,
            max_point_fpr=target_pt_fpr,
            fpr_quantile=pc.benign_fpr_bootstrap_quantile,
            pi_str=pi_str,
            pi_win=pi_win,
            tau_text_high_max_benign_fpr=tau_tx_fpr,
            tau_text_high_space=tau_tx_space,
            tau_text_high_floor=tau_tx_floor,
            require_normal_argmax=req_argmax,
            costs=primary_costs,
            class_names=names,
            min_known_recall_t1=cfg.tier1.min_known_recall,
            min_lofo_recall_t1=cfg.tier1.min_lofo_recall,
            seed=released_seed,
        )
        # If the released seed differs from the LOFO seed (legacy fallback only), align benign quantiles gently.
        ben_oof = opt_y == 0
        ben_va = va.y == 0
        if ben_oof.any() and ben_va.any():
            if abs(float(np.median(ood_d[ben_va])) - float(np.median(opt_ood[ben_oof]))) > 1e-4:
                q_lam = (
                    float(np.clip((opt_ood[ben_oof] < opt_params["lambda_ood"]).mean(), 0.0, 1.0))
                    if opt_params["lambda_ood"] < 1e8
                    else 1.0
                )
                if opt_params["lambda_ood"] < 1e8:
                    opt_params["lambda_ood"] = float(np.quantile(ood_d[ben_va], q_lam))
                if opt_params["delta_traffic"] < OFF:
                    q_dtr = float((opt_dtr[ben_oof] < opt_params["delta_traffic"]).mean())
                    opt_params["delta_traffic"] = float(np.quantile(d_tr[ben_va], np.clip(q_dtr, 0.0, 1.0)))
                q_th = float(np.clip((opt_probs[ben_oof, 0] < opt_params["theta"]).mean(), 0.0, 1.0))
                opt_params["theta"] = float(np.quantile(p_fused[ben_va, 0], q_th))
                beta_tmp = float(opt_params["beta_text"])
                q_tmp = q_text_by_beta.get(beta_tmp, q_text_by_beta[float(pc.text_length_beta_grid[0])])
                d_tx_tmp, q_adj_tmp = text_disagreement(q_tmp, q_traffic, pi_str=pi_str, pi_win=pi_win)
                for scale in (1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.15, 0.05, 0.0):
                    th_try = (
                        float(np.quantile(p_fused[ben_va, 0], np.clip(q_th * scale, 0.0, 1.0)))
                        if scale > 0
                        else 0.0
                    )
                    lam_try = (
                        float(np.quantile(ood_d[ben_va], np.clip(1.0 - (1.0 - q_lam) * scale, 0.0, 1.0)))
                        if opt_params["lambda_ood"] < 1e8 and scale > 0
                        else opt_params["lambda_ood"]
                    )
                    v_chk, _, _ = decide(
                        p_fused,
                        q_tmp,
                        rules,
                        th_try,
                        opt_params["tau_m"],
                        OFF,
                        ood_distance=ood_d if scorer.knn is not None else None,
                        lambda_ood=lam_try if scorer.knn is not None else float("inf"),
                        d_traffic=d_tr if p_img is not None else None,
                        delta_traffic=opt_params["delta_traffic"],
                        d_text=d_tx_tmp if opt_params["delta_text"] < OFF else None,
                        delta_text=opt_params["delta_text"],
                        q_text_adj=q_adj_tmp,
                        q_traffic=q_traffic,
                        tau_text_high=opt_params["tau_text_high"],
                        tau_text_high_space=tau_tx_space,
                        require_normal_argmax=req_argmax,
                        class_names=names,
                    )
                    esc_b = v_chk[ben_va] != "normal"
                    ub_fpr = _cluster_fpr_quantile(
                        esc_b,
                        clusters[ben_va],
                        quantile=pc.benign_fpr_bootstrap_quantile,
                        n_boot=200,
                        seed=released_seed,
                    )
                    if (
                        float(esc_b.mean()) <= pc.benign_false_escalation_budget
                        and ub_fpr <= pc.benign_false_escalation_budget
                    ):
                        opt_params["theta"] = th_try
                        opt_params["lambda_ood"] = lam_try
                        q_th = float(np.clip((p_fused[ben_va, 0] < th_try).mean(), 0.0, 1.0))
                        q_lam = (
                            float(np.clip((ood_d[ben_va] < lam_try).mean(), 0.0, 1.0))
                            if lam_try < 1e8
                            else 1.0
                        )
                        break
                rng_ci = np.random.default_rng(released_seed + 101)
                ben_cl_va = clusters[ben_va]
                uniq_cl_va = np.unique(ben_cl_va)
                if len(uniq_cl_va) > 1:
                    cl_idx = {c: np.flatnonzero(ben_cl_va == c) for c in uniq_cl_va}
                    th_d, lam_d, dtr_d = [], [], []
                    q_dtr_va = (
                        float(np.clip((d_tr[ben_va] < opt_params["delta_traffic"]).mean(), 0.0, 1.0))
                        if opt_params["delta_traffic"] < OFF
                        else 1.0
                    )
                    for _ in range(200):
                        picked = rng_ci.choice(uniq_cl_va, size=len(uniq_cl_va), replace=True)
                        ii = np.concatenate([cl_idx[c] for c in picked])
                        th_d.append(float(np.quantile(p_fused[ben_va, 0][ii], q_th)))
                        if opt_params["lambda_ood"] < 1e8:
                            lam_d.append(float(np.quantile(ood_d[ben_va][ii], q_lam)))
                        if opt_params["delta_traffic"] < OFF:
                            dtr_d.append(float(np.quantile(d_tr[ben_va][ii], q_dtr_va)))
                    cis = {
                        "theta": [
                            float(min(float(np.quantile(th_d, 0.025)), opt_params["theta"])),
                            float(max(float(np.quantile(th_d, 0.975)), opt_params["theta"])),
                        ],
                        "lambda_ood": [
                            float(min(float(np.quantile(lam_d, 0.025)), opt_params["lambda_ood"])),
                            float(max(float(np.quantile(lam_d, 0.975)), opt_params["lambda_ood"])),
                        ]
                        if lam_d
                        else [float(opt_params["lambda_ood"]), float(opt_params["lambda_ood"])],
                        "delta_traffic": [
                            float(min(float(np.quantile(dtr_d, 0.025)), opt_params["delta_traffic"])),
                            float(max(float(np.quantile(dtr_d, 0.975)), opt_params["delta_traffic"])),
                        ]
                        if dtr_d
                        else [float(opt_params["delta_traffic"]), float(opt_params["delta_traffic"])],
                    }
        # Only fall back to val-only gamma_t1 tuning if LOFO OOF lacked tier1_probs.
        if opt_t1 is None and t1_p is not None:
            t1_params, _ = optimize_thresholds_lofo(
                p_fused,
                va.y,
                clusters,
                ood_d,
                d_tr,
                q_text_by_beta,
                q_traffic,
                rules,
                tier1_probs=t1_p,
                periodicity_peak=peaks,
                window_strings=f_strs,
                outbound_upload_nodns=outbound_va,
                budget=pc.benign_false_escalation_budget,
                max_point_fpr=target_pt_fpr,
                fpr_quantile=pc.benign_fpr_bootstrap_quantile,
                pi_str=pi_str,
                pi_win=pi_win,
                tau_text_high_max_benign_fpr=tau_tx_fpr,
                tau_text_high_space=tau_tx_space,
                tau_text_high_floor=tau_tx_floor,
                require_normal_argmax=req_argmax,
                costs=primary_costs,
                class_names=names,
                min_known_recall_t1=cfg.tier1.min_known_recall,
                min_lofo_recall_t1=cfg.tier1.min_lofo_recall,
                seed=released_seed,
            )
            opt_params["gamma_t1"] = t1_params["gamma_t1"]
        selected_on = f"lofo_val_pool_seed{released_seed}"
    elif scorer.fusion is not None:
        opt_params, cis = optimize_thresholds_lofo(
            p_fused,
            va.y,
            clusters,
            ood_d,
            d_tr,
            q_text_by_beta,
            q_traffic,
            rules,
            tier1_probs=t1_p,
            periodicity_peak=peaks,
            window_strings=f_strs,
            outbound_upload_nodns=outbound_va,
            budget=pc.benign_false_escalation_budget,
            max_point_fpr=target_pt_fpr,
            fpr_quantile=pc.benign_fpr_bootstrap_quantile,
            pi_str=pi_str,
            pi_win=pi_win,
            tau_text_high_max_benign_fpr=tau_tx_fpr,
            tau_text_high_space=tau_tx_space,
            tau_text_high_floor=tau_tx_floor,
            require_normal_argmax=req_argmax,
            costs=primary_costs,
            class_names=names,
            min_known_recall_t1=cfg.tier1.min_known_recall,
            min_lofo_recall_t1=cfg.tier1.min_lofo_recall,
            seed=released_seed,
        )
        selected_on = "val"
    else:
        s0 = q_text_by_beta[float(pc.text_length_beta_grid[0])]
        theta, tau_m, tau_s = operating_point(
            p_fused,
            va.y,
            s0,
            rules,
            pc.benign_false_escalation_budget,
            pc.string_extra_budget,
            cfg.evaluation,
            costs=primary_costs,
        )
        opt_params = {
            "gamma_t1": 0.0,
            "theta": theta,
            "tau_m": tau_m,
            "lambda_ood": 1e9,
            "delta_traffic": OFF,
            "delta_text": OFF,
            "tau_text_high": OFF,
            "beta_text": 0.0,
            "tau_s": tau_s,
        }
        cis = {}
        selected_on = "val"

    beta_sel = float(opt_params["beta_text"])
    q_sel = q_text_by_beta.get(beta_sel, q_text_by_beta[float(pc.text_length_beta_grid[0])])
    d_tx_sel, q_adj_sel = text_disagreement(q_sel, q_traffic, pi_str=pi_str, pi_win=pi_win)
    t1_filt = np.zeros(len(va), dtype=bool)
    if t1_p is not None and opt_params["gamma_t1"] > 0.0:
        esc, _ = tier1_should_escalate(
            t1_p,
            opt_params["gamma_t1"],
            peaks,
            f_strs,
            outbound_upload_nodns=outbound_va,
        )
        t1_filt = ~esc

    verdict, _, family = decide(
        p_fused,
        q_sel,
        rules,
        opt_params["theta"],
        opt_params["tau_m"],
        opt_params.get("tau_s", OFF),
        ood_distance=ood_d if scorer.knn is not None else None,
        lambda_ood=opt_params["lambda_ood"] if scorer.knn is not None else float("inf"),
        d_traffic=d_tr if p_img is not None else None,
        delta_traffic=opt_params["delta_traffic"],
        d_text=d_tx_sel if opt_params["delta_text"] < OFF else None,
        delta_text=opt_params["delta_text"],
        q_text_adj=q_adj_sel,
        q_traffic=q_traffic,
        tau_text_high=float(opt_params.get("tau_text_high", OFF)),
        tau_text_high_space=tau_tx_space,
        require_normal_argmax=req_argmax,
        tier1_filtered=t1_filt,
        class_names=names,
    )
    benign, unknown, attack = va.y == 0, va.y == UNKNOWN, va.y > 0
    ood_space = (
        scorer.knn.space
        if scorer.knn is not None
        else getattr(getattr(cfg, "ood", None), "space", "stage1_concat")
    )
    th = Thresholds(
        temperature=top_temp,
        theta=float(opt_params["theta"]),
        tau_m=float(opt_params["tau_m"]),
        tau_s=float(opt_params.get("tau_s", OFF)),
        budget=pc.benign_false_escalation_budget,
        string_extra_budget=pc.string_extra_budget,
        gamma_t1=float(opt_params["gamma_t1"]),
        lambda_ood=float(opt_params["lambda_ood"]),
        delta_traffic=float(opt_params["delta_traffic"]),
        delta_text=float(opt_params["delta_text"]),
        tau_text_high=float(opt_params.get("tau_text_high", OFF)),
        tau_text_high_space=tau_tx_space,
        require_normal_argmax=req_argmax,
        ood_space=ood_space,
        beta_text=beta_sel,
        pi_str=pi_str,
        pi_win=pi_win,
        text_temperature=text_t,
        text_bias=text_b,
        cost_scenario=cfg.cost_scenarios.primary if hasattr(cfg, "cost_scenarios") else "S0",
        calibrators=calibrators,
        threshold_cis=cis,
        validation={
            "benign_windows": float(benign.sum()),
            "known_attack_windows": float(attack.sum()),
            "unknown_windows": float(unknown.sum()),
            "benign_false_escalation": float((verdict[benign] != "normal").mean()),
            "unknown_to_normal_leakage": float((verdict[unknown] == "normal").mean())
            if unknown.any()
            else float("nan"),
            "unknown_named_as_known_family": float((verdict[unknown] == "malicious").mean())
            if unknown.any()
            else float("nan"),
            "known_attack_missed": float((verdict[attack] == "normal").mean()),
            "known_attack_named_correctly": float((family[attack] == va.y[attack]).mean()),
            "cost_per_1000": float(window_costs(primary_costs, va.y, verdict, family).mean() * 1000),
            "rule_hits_on_benign": float(sum(bool(h) for h, b in zip(rules, benign, strict=True) if b)),
        },
        provenance=stamp(
            cfg,
            tier1_sha256=scorer.tier1_sha,
            conn_checkpoint_sha256=scorer.conn_sha,
            image_sha256=scorer.image_sha,
            text_adapter_sha256=scorer.text_sha,
            fusion_sha256=scorer.fusion_sha,
            selected_on=selected_on,
            released_seed=released_seed,
            text_backbone=scorer.text_backbone,
            ood_space=ood_space,
            classes=names,
        ),
    )
    write_json(out or pc.thresholds_file, json.loads(th.model_dump_json()))
    logger.bind(
        temperature=round(top_temp, 4),
        theta=round(th.theta, 4),
        tau_m=round(th.tau_m, 4),
        lambda_ood=round(th.lambda_ood, 4),
        delta_traffic=round(th.delta_traffic, 4),
        delta_text=round(th.delta_text, 4),
        tau_text_high=round(th.tau_text_high, 4),
        gamma_t1=round(th.gamma_t1, 4),
        **th.validation,
    ).info("thresholds selected on validation")
    return th


__all__ = [
    "COST_SCENARIOS",
    "NO_FAMILY",
    "OFF",
    "Scorer",
    "Thresholds",
    "_largest_threshold",
    "apply_calibrated_logits",
    "decide",
    "dissenting_view_for_window",
    "energy_score",
    "jsd_binary",
    "jsd_categorical",
    "load_thresholds",
    "operating_point",
    "optimize_thresholds_lofo",
    "prior_adjust_binary_prob",
    "prior_adjusted_logits",
    "rule_family_hint",
    "select_thresholds",
    "text_disagreement",
    "text_sha256",
    "traffic_disagreement",
    "window_costs",
]
