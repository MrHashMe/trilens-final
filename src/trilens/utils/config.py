"""Validated configuration: every hyper-parameter lives in configs/*.toml and is checked here at startup."""

import hashlib
import json
import tomllib
from pathlib import Path, PurePath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base for every boundary contract: strict types, no extra keys, immutable, finite floats."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class Paths(StrictModel):
    """Repository-relative locations of inputs and artefacts."""

    raw_toniot: Path
    raw_strings: Path
    processed: Path
    models: Path
    checkpoints: Path
    outputs: Path
    logs: Path
    samples: Path


class DataConfig(StrictModel):
    """Window construction, cleaning and split design (Role A)."""

    window_seconds: int = Field(gt=0, le=3600)
    max_events: int = Field(ge=16, le=4096)
    local_networks: list[str] = Field(min_length=1)
    router_ip: str
    excluded_families: list[str]
    min_attack_fraction: float = Field(gt=0.0, le=1.0)
    known_families: list[str] = Field(min_length=2)
    validation_family: str
    heldout_families: list[str] = Field(min_length=1)
    heldout_service: str
    split_fractions: dict[Literal["train", "val", "report_test", "sealed_test"], float]
    embargo_slots: int = Field(ge=0, le=12)
    max_strings_per_window: int = Field(ge=0, le=64)
    prepare_chunks: int = Field(ge=1, le=256)

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        fams = [*self.known_families, self.validation_family, *self.heldout_families, *self.excluded_families]
        if len(fams) != len(set(fams)):
            raise ValueError(f"a family appears in more than one role: {fams}")
        if abs(sum(self.split_fractions.values()) - 1.0) > 1e-9 or len(self.split_fractions) != 4:
            raise ValueError("split_fractions must define train/val/report_test/sealed_test summing to 1")
        return self


class LedgerConfig(StrictModel):
    """Allocation of the project-wide 10,000 fine-tuning item cap."""

    cap: int = Field(gt=0, le=10_000)
    windows: int = Field(gt=0)
    strings: int = Field(gt=0)
    reserved: int = Field(ge=0)

    @model_validator(mode="after")
    def _fits(self) -> LedgerConfig:
        if self.windows + self.strings + self.reserved > self.cap:
            raise ValueError("ledger allocation exceeds the cap")
        return self


class StringsConfig(StrictModel):
    """String-view dataset assembly (Role C)."""

    per_source: dict[str, int]
    val_items: int = Field(gt=0)
    test_items: int = Field(gt=0)
    max_chars: int = Field(ge=16, le=512)


class ScratchConfig(StrictModel):
    """Conn-sequence Transformer trained from random init (Role B)."""

    d_model: int = Field(ge=32, le=1024)
    n_layers: int = Field(ge=1, le=12)
    n_heads: int = Field(ge=1, le=16)
    ffn: int = Field(ge=32, le=4096)
    dropout: float = Field(ge=0.0, lt=1.0)
    lr: float = Field(gt=0.0, lt=1.0)
    weight_decay: float = Field(ge=0.0, lt=1.0)
    warmup_frac: float = Field(gt=0.0, lt=1.0)
    grad_clip: float = Field(gt=0.0)
    batch_size: int = Field(ge=1, le=1024)
    epochs: int = Field(ge=1, le=200)
    patience: int = Field(ge=1)
    event_dropout: float = Field(ge=0.0, lt=0.5)
    crop_min: float = Field(gt=0.0, le=1.0)
    class_balance: bool

    @model_validator(mode="after")
    def _heads(self) -> ScratchConfig:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        return self


class FinetuneConfig(StrictModel):
    """ModernBERT-base + LoRA string classifier (Role C)."""

    base_dir: Path
    lora_r: int = Field(ge=1, le=256)
    lora_alpha: int = Field(ge=1)
    lora_dropout: float = Field(ge=0.0, lt=1.0)
    target_modules: list[str] = Field(min_length=1)
    max_length: int = Field(ge=8, le=512)
    lr: float = Field(gt=0.0, lt=1.0)
    weight_decay: float = Field(ge=0.0, lt=1.0)
    warmup_frac: float = Field(gt=0.0, lt=1.0)
    grad_clip: float = Field(gt=0.0)
    batch_size: int = Field(ge=1, le=512)
    epochs: int = Field(ge=1, le=50)
    patience: int = Field(ge=1)
    evals_per_epoch: int = Field(ge=1)


class PipelineConfig(StrictModel):
    """Prototype runtime settings; the decision thresholds themselves come from validation (thresholds.json)."""

    thresholds_file: Path
    benign_false_escalation_budget: float = Field(gt=0.0, lt=0.5)
    string_extra_budget: float = Field(ge=0.0, lt=0.5)
    max_input_bytes: int = Field(gt=0)
    min_events_to_assess: int = Field(ge=1)
    attack_version: str

    @model_validator(mode="after")
    def _check(self) -> PipelineConfig:
        if self.string_extra_budget >= self.benign_false_escalation_budget:
            raise ValueError("string_extra_budget is a share of benign_false_escalation_budget and must be smaller")
        return self


class EvalConfig(StrictModel):
    """Evaluation settings shared by every model (Role A)."""

    bootstrap_resamples: int = Field(ge=100, le=100_000)
    ece_bins: int = Field(ge=5, le=50)
    ci_level: float = Field(gt=0.5, lt=1.0)
    costs: dict[Literal["missed_attack", "benign_to_anomalous", "false_malicious", "attack_to_anomalous"], float]
    latency_windows: int = Field(ge=10)


class Config(StrictModel):
    """Root configuration (configs/default.toml)."""

    seed: int = Field(ge=0)
    threads: int = Field(ge=1, le=256)
    paths: Paths
    data: DataConfig
    ledger: LedgerConfig
    strings: StringsConfig
    scratch: ScratchConfig
    finetune: FinetuneConfig
    pipeline: PipelineConfig
    evaluation: EvalConfig


def load_config(path: Path = Path("configs/default.toml")) -> Config:
    """Parse TOML and validate it in JSON mode (strings become Paths; any wrong type raises clearly).

    Args:
        path: TOML file.

    Returns:
        The frozen, validated configuration.
    """
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return Config.model_validate_json(json.dumps(raw))


def config_hash(cfg: StrictModel) -> str:
    """Short sha256 of a config's canonical JSON, stamped into every output (paths in POSIX form on every OS)."""

    def posix(v: object) -> object:
        if isinstance(v, PurePath):
            return v.as_posix()
        if isinstance(v, dict):
            return {k: posix(x) for k, x in v.items()}
        return [posix(x) for x in v] if isinstance(v, list | tuple) else v

    canonical = json.dumps(posix(cfg.model_dump()), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
