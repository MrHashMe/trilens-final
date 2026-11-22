"""Scoring with the released models, the open-world decision rule, and threshold selection on validation.

Threshold selection, evaluation and the demo all call :class:`Scorer` and :func:`decide`, so the reported numbers
come from the same code path the prototype runs.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from loguru import logger
from pydantic import Field

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.data.fetch import sha256_file
from trilens.data.windows import event_feature_names
from trilens.evaluation.calibration import fit_temperature, softmax
from trilens.models.conn import ConnTransformer
from trilens.models.train import predict_conn
from trilens.pipeline.rules import RuleSet, load_rules, match
from trilens.pipeline.verdict import Provenance
from trilens.utils.config import Config, EvalConfig, StrictModel, config_hash
from trilens.utils.provenance import ReleaseManifest, git_sha, stamp, write_json


class Thresholds(StrictModel):
    """configs/thresholds.json: chosen on the validation split only, with the evidence for the choice."""

    temperature: float = Field(gt=0.0)
    theta: float = Field(ge=0.0, le=1.0)
    tau_m: float = Field(ge=0.0, le=1.01)
    tau_s: float = Field(ge=0.0, le=1.01)
    budget: float = Field(gt=0.0, lt=1.0)
    string_extra_budget: float = Field(ge=0.0, lt=1.0)
    validation: dict[str, float]
    provenance: dict[str, object]


def load_thresholds(path: Path) -> Thresholds:
    """Read the validated thresholds file."""
    return Thresholds.model_validate_json(path.read_text(encoding="utf-8"))


class Scorer:
    """Released conn model + LoRA string model + Tier-0 rules, loaded with integrity checks."""

    def __init__(self, cfg: Config, with_text: bool = True) -> None:
        """Load release checkpoints listed in checkpoints/release/manifest.json, verifying their sha256."""
        rel = cfg.paths.checkpoints / "release"
        manifest = ReleaseManifest.model_validate_json((rel / "manifest.json").read_text(encoding="utf-8"))
        for key in ("conn", "text") if with_text else ("conn",):
            entry = getattr(manifest, key)
            if entry is None:
                raise RuntimeError(f"no released {key} model in {rel / 'manifest.json'} (run `just train`)")
            for f in entry.files:
                if sha256_file(rel / f.file) != f.sha256:
                    raise RuntimeError(f"release checkpoint {f.file} does not match its manifest hash")
        conn_file = next(f for f in manifest.conn.files if f.file.endswith(".safetensors"))
        self.conn, self.conn_meta = ConnTransformer.load(rel / conn_file.file)
        if self.conn_meta.features != event_feature_names() or self.conn_meta.classes != classes(cfg):
            raise RuntimeError("released conn checkpoint was trained on a different feature set or label space")
        self.conn_sha = conn_file.sha256
        self.text_sha = None
        self.text = self.tok = None
        if with_text:
            from trilens.models.text import load_lora, load_tokenizer

            self.tok = load_tokenizer(cfg.finetune.base_dir)
            self.text = load_lora(cfg.finetune, rel / "text")
            self.text_sha = next(f.sha256 for f in manifest.text.files if f.file.endswith(".safetensors"))
        self.cfg = cfg
        self.rules: RuleSet = load_rules()
        self.cache: dict[str, float] = {}

    def conn_logits(self, ws: WindowSet) -> np.ndarray:
        """Uncalibrated class logits per window."""
        return predict_conn(self.conn, ws)

    def string_scores(self, per_window: list[list[str]]) -> np.ndarray:
        """Window string score = max P(malicious) over its strings (NaN when the window has none)."""
        from trilens.models.text import score_strings

        todo = sorted({s for ss in per_window for s in ss} - self.cache.keys())
        if todo and self.text is not None and self.tok is not None:
            logger.bind(strings=len(todo)).info("scoring new strings")
            self.cache.update(zip(todo, score_strings(self.text, self.tok, todo, self.cfg.finetune.max_length),
                                  strict=True))
        return np.array([max((self.cache[s] for s in ss), default=np.nan) if self.text is not None else np.nan
                         for ss in per_window])

    def rule_hits(self, ws: WindowSet) -> list[list[str]]:
        """Tier-0 rule ids per window, with the action of the first (allowlist rules sort first)."""
        out = []
        for strings, host in ws.meta.select("strings", "orig_h").iter_rows():
            out.append([f"{r.id}:{r.action}" for r in match(self.rules, list(strings or []), host)])
        return out

    def provenance(self, thresholds_path: Path | None) -> Provenance:
        """Provenance block for verdicts."""
        th_sha = text_sha256(thresholds_path) if thresholds_path and thresholds_path.exists() else None
        return Provenance(conn_checkpoint_sha256=self.conn_sha, text_adapter_sha256=self.text_sha,
                          thresholds_sha256=th_sha, config_hash=config_hash(self.cfg), git_sha=git_sha())


def text_sha256(path: Path) -> str:
    """sha256 of a text file as committed (LF, .gitattributes), also from a Windows-written CRLF working copy."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


NO_FAMILY = -1
OFF = 1.01  # a threshold above any probability: disables that branch


def decide(probs: np.ndarray, string_score: np.ndarray, rules: list[list[str]], theta: float, tau_m: float,
           tau_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open-world decision per window -> (verdict, reason, family index or ``NO_FAMILY``).

    Tier-0 rules decide first. Otherwise, following the proposal's rule: calibrated P(normal) >= ``theta`` -> normal,
    unless the string view disagrees (score >= ``tau_s``) -> anomalous/views_disagree; else the most likely attack
    class with probability >= ``tau_m`` -> malicious with that family; else anomalous/low_confidence.
    """
    p_normal, p_attack = probs[:, 0], probs[:, 1:].max(1)
    family = np.where(p_attack >= tau_m, 1 + probs[:, 1:].argmax(1), NO_FAMILY)
    benign = p_normal >= theta
    verdict = np.where(benign, "normal", np.where(family >= 0, "malicious", "anomalous")).astype(object)
    reason = np.where(benign, "normal_above_theta", np.where(family >= 0, "attack_above_tau_m", "low_confidence")
                      ).astype(object)
    disagree = benign & (np.nan_to_num(string_score, nan=-1.0) >= tau_s)
    verdict[disagree], reason[disagree] = "anomalous", "views_disagree"
    family[verdict != "malicious"] = NO_FAMILY
    for i, hits in enumerate(rules):
        if hits:
            verdict[i], reason[i], family[i] = hits[0].split(":")[1], "tier0_rule", NO_FAMILY
    return verdict, reason, family


def window_costs(costs: dict[str, float], y: np.ndarray, verdict: np.ndarray, family: np.ndarray) -> np.ndarray:
    """Cost of each window's verdict under the proposal's cost model (y: 0 benign, >0 known family, UNKNOWN).

    A malicious verdict is a false alarm when the window is benign or the family it names is wrong (an unseen family
    can never be named correctly); a rule hit names no family, so on an attack it costs nothing.
    """
    attack, benign = y != 0, y == 0
    wrong_family = (verdict == "malicious") & (family != NO_FAMILY) & (family != y)
    return ((attack & (verdict == "normal")) * costs["missed_attack"]
            + (attack & (verdict == "anomalous")) * costs["attack_to_anomalous"]
            + (benign & (verdict == "anomalous")) * costs["benign_to_anomalous"]
            + ((benign & (verdict == "malicious")) | (attack & wrong_family)) * costs["false_malicious"])


def _largest_threshold(scores: np.ndarray, allowed: int) -> float:
    """Largest t with at most ``allowed`` of ``scores`` strictly below it."""
    s = np.sort(scores)
    if allowed <= 0:
        return float(s[0]) if len(s) else 0.0
    return float(s[allowed]) if allowed < len(s) else 1.0


def operating_point(probs: np.ndarray, y: np.ndarray, string_score: np.ndarray, rules: list[list[str]],
                    budget: float, string_extra: float, ev: EvalConfig) -> tuple[float, float, float]:
    """Choose (theta, tau_m, tau_s) on validation; every system gets its operating point from this function.

    theta is the largest value keeping benign false escalation (rules + conn) within ``budget - string_extra``: missed
    attacks dominate the cost model, so the escalation cap binds. tau_s lets the string view escalate at most
    ``string_extra`` more benign windows. tau_m (name a family vs anomalous) minimises the validation cost.
    """
    benign, n_benign = y == 0, int((y == 0).sum())
    rule_mal = np.array([bool(h) and h[0].endswith(":malicious") for h in rules], dtype=bool)
    allowed = int(np.floor((budget - string_extra) * n_benign)) - int((benign & rule_mal).sum())
    if allowed < 0:
        logger.bind(rule_hits=int((benign & rule_mal).sum()), n_benign=n_benign).warning(
            "Tier-0 rules alone exceed the benign escalation budget")
    theta = _largest_threshold(probs[benign & ~rule_mal, 0], allowed)
    cand = np.sort(string_score[benign & ~rule_mal & (probs[:, 0] >= theta) & ~np.isnan(string_score)])[::-1]
    extra = int(np.floor(string_extra * n_benign))
    tau_s = float(np.nextafter(cand[extra], 2.0)) if extra < len(cand) else OFF
    escalated = ~rule_mal & (probs[:, 0] < theta)
    grid = np.unique(np.r_[probs[escalated, 1:].max(1), OFF])
    cost = [window_costs(ev.costs, y, *decide(probs, string_score, rules, theta, t, tau_s)[::2]).sum() for t in grid]
    tau_m = float(grid[int(np.flatnonzero(np.isclose(cost, min(cost)))[-1])])  # ties -> name fewer families
    return theta, tau_m, min(tau_s, OFF)


def select_thresholds(cfg: Config, out: Path | None = None) -> Thresholds:
    """Fit the temperature and choose theta, tau_m, tau_s on validation; write configs/thresholds.json."""
    pc = cfg.pipeline
    scorer = Scorer(cfg)
    va = load_windows(cfg, ("val",), purpose="thresholds")
    logits = scorer.conn_logits(va)
    known = va.y != UNKNOWN
    temperature = fit_temperature(logits[known], va.y[known])
    probs = softmax(logits, temperature)
    rules = scorer.rule_hits(va)
    s = scorer.string_scores([list(x or []) for x in va.meta["strings"].to_list()])
    theta, tau_m, tau_s = operating_point(probs, va.y, s, rules, pc.benign_false_escalation_budget,
                                          pc.string_extra_budget, cfg.evaluation)
    verdict, _, family = decide(probs, s, rules, theta, tau_m, tau_s)
    benign, unknown, attack = va.y == 0, va.y == UNKNOWN, va.y > 0
    th = Thresholds(
        temperature=temperature, theta=theta, tau_m=tau_m, tau_s=tau_s, budget=pc.benign_false_escalation_budget,
        string_extra_budget=pc.string_extra_budget,
        validation={
            "benign_windows": float(benign.sum()), "known_attack_windows": float(attack.sum()),
            "unknown_windows": float(unknown.sum()),
            "benign_false_escalation": float((verdict[benign] != "normal").mean()),
            "unknown_to_normal_leakage": float((verdict[unknown] == "normal").mean()) if unknown.any() else float("nan"),
            "unknown_named_as_known_family": float((verdict[unknown] == "malicious").mean()) if unknown.any()
            else float("nan"),
            "known_attack_missed": float((verdict[attack] == "normal").mean()),
            "known_attack_named_correctly": float((family[attack] == va.y[attack]).mean()),
            "cost_per_1000": float(window_costs(cfg.evaluation.costs, va.y, verdict, family).mean() * 1000),
            "rule_hits_on_benign": float(sum(bool(h) for h, b in zip(rules, benign, strict=True) if b)),
        },
        provenance=stamp(cfg, conn_checkpoint_sha256=scorer.conn_sha, text_adapter_sha256=scorer.text_sha,
                         selected_on="val", classes=classes(cfg)),
    )
    write_json(out or pc.thresholds_file, json.loads(th.model_dump_json()))
    logger.bind(temperature=round(temperature, 4), theta=round(theta, 4), tau_m=round(tau_m, 4),
                tau_s=round(tau_s, 4), **th.validation).info("thresholds selected on validation")
    return th
