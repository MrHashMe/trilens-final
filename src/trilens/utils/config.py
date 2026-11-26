"""Validated configuration: every hyper-parameter lives in configs/*.toml and is checked here at startup."""

import hashlib
import ipaddress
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
    raw_cic2017: Path = Path("data/raw/cic2017")
    raw_uwf: Path = Path("data/raw/uwf")
    raw_attack: Path = Path("data/raw/attack")
    reference: Path = Path("data/reference")
    processed: Path
    models: Path
    checkpoints: Path
    outputs: Path
    experiments: Path = Path("experiments")
    logs: Path
    samples: Path


class DataConfig(StrictModel):
    """Window construction, cleaning and split design (Role A)."""

    window_seconds: int = Field(gt=0, le=3600)
    max_events: int = Field(ge=16, le=4096)
    local_networks: list[str] = Field(min_length=1)
    cic_local_networks: list[str] = Field(
        default_factory=lambda: ["192.168.10.0/24", "172.16.0.1/32", "205.174.165.0/24"],
        min_length=1,
    )
    router_ip: str
    excluded_families: list[str]
    min_attack_fraction: float = Field(gt=0.0, le=1.0)
    known_families: list[str] = Field(min_length=2)
    validation_family: str
    heldout_families: list[str] = Field(min_length=1)
    heldout_service: str
    split_fractions: dict[Literal["train", "val", "report_test", "sealed_test"], float]
    embargo_slots: int = Field(ge=0, le=12)
    pure_normal_holdout_hosts: int = Field(default=25, ge=0, le=200)
    max_strings_per_window: int = Field(ge=0, le=64)
    prepare_chunks: int = Field(ge=1, le=256)
    has_dns_drop_prob: float = Field(default=0.25, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        for field_name, cidrs in (
            ("local_networks", self.local_networks),
            ("cic_local_networks", self.cic_local_networks),
        ):
            for cidr in cidrs:
                try:
                    ipaddress.ip_network(cidr, strict=False)
                except ValueError as exc:
                    raise ValueError(f"invalid CIDR in {field_name}: {cidr!r}") from exc
        try:
            ipaddress.ip_address(self.router_ip)
        except ValueError as exc:
            raise ValueError(f"invalid router_ip: {self.router_ip!r}") from exc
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
    hard_neg_strings: int = Field(default=0, ge=0)
    hand_labelled_windows: int = Field(default=0, ge=0)
    feedback_reservoir: int = Field(default=0, ge=0)
    reserved: int = Field(default=0, ge=0)
    ssl_external_unlabelled: bool = False

    @property
    def planned_supervised(self) -> int:
        """Total planned supervised items across active pools (excluding safety buffer)."""
        return (
            self.windows
            + self.strings
            + self.hard_neg_strings
            + self.hand_labelled_windows
            + self.feedback_reservoir
        )

    @model_validator(mode="after")
    def _fits(self) -> LedgerConfig:
        if self.planned_supervised + self.reserved > self.cap:
            raise ValueError("ledger allocation exceeds the cap")
        return self


class StringsConfig(StrictModel):
    """String-view dataset assembly (Role C)."""

    per_source: dict[str, int]
    val_items: int = Field(gt=0)
    test_items: int = Field(gt=0)
    max_chars: int = Field(ge=16, le=512)
    hard_neg_file: Path = Path("data/reference/hard_neg_strings.csv")
    hard_neg_train: int = Field(default=300, ge=0)
    hard_neg_val: int = Field(default=75, ge=0)
    hard_neg_test: int = Field(default=150, ge=0)


class ScratchConfig(StrictModel):
    """Conn-sequence Transformer trained from random init (Role B)."""

    d_model: int = Field(ge=32, le=1024)
    n_layers: int = Field(ge=1, le=12)
    n_heads: int = Field(ge=1, le=16)
    ffn: int = Field(ge=32, le=4096)
    dropout: float = Field(ge=0.0, lt=1.0)
    lr: float = Field(gt=0.0, lt=1.0)
    weight_decay: float = Field(ge=0.0, lt=1.0)
    label_smoothing: float = Field(default=0.03, ge=0.0, lt=0.5)
    warmup_frac: float = Field(gt=0.0, lt=1.0)
    grad_clip: float = Field(gt=0.0)
    batch_size: int = Field(ge=1, le=1024)
    epochs: int = Field(ge=1, le=200)
    min_epochs: int = Field(default=12, ge=1, le=200)
    patience: int = Field(ge=1)
    use_swa: bool = False
    swa_start_frac: float = Field(default=0.7, ge=0.0, le=1.0)
    swa_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    event_dropout: float = Field(ge=0.0, lt=0.5)
    crop_min: float = Field(gt=0.0, le=1.0)
    class_balance: bool
    tau_la: float = Field(default=1.0, ge=0.0, le=2.0)
    supcon_weight: float = Field(default=0.1, ge=0.0, le=2.0)
    supcon_temp: float = Field(default=0.07, gt=0.0, le=1.0)
    sd_floor: float = Field(default=0.1, gt=0.0, le=10.0)
    norm_clip: float = Field(default=10.0, gt=0.0, le=100.0)
    ssl_epochs: int = Field(default=10, ge=1, le=100)
    ssl_mask_prob: float = Field(default=0.15, gt=0.0, lt=0.8)

    @model_validator(mode="after")
    def _heads(self) -> ScratchConfig:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        return self


class TrafficImageConfig(StrictModel):
    """Dual-branch 2D Temporal-Spectral TrafficImageCNN (Modality 3, Role B)."""

    time_bins: int = Field(default=60, ge=10, le=300)
    semantic_bins: int = Field(default=32, ge=8, le=128)
    channels: int = Field(default=3, ge=1, le=8)
    stft_n_fft: int = Field(default=64, ge=16, le=256)
    stft_hop_length: int = Field(default=5, ge=1, le=60)
    periodicity_lags: int = Field(default=150, ge=10, le=300)
    d_embed: int = Field(default=256, ge=32, le=1024)
    d_raster: int = Field(default=192, ge=32, le=512)
    d_stft: int = Field(default=32, ge=8, le=256)
    d_period: int = Field(default=32, ge=8, le=256)
    dropout: float = Field(default=0.25, ge=0.0, lt=1.0)
    lr: float = Field(default=1e-3, gt=0.0, lt=1.0)
    weight_decay: float = Field(default=0.05, ge=0.0, lt=1.0)
    label_smoothing: float = Field(default=0.03, ge=0.0, lt=0.5)
    grad_clip: float = Field(default=1.0, gt=0.0)
    batch_size: int = Field(default=32, ge=1, le=1024)
    epochs: int = Field(default=20, ge=1, le=200)
    use_swa: bool = False
    swa_start_frac: float = Field(default=0.7, ge=0.0, le=1.0)
    swa_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    tau_la: float = Field(default=1.0, ge=0.0, le=2.0)
    supcon_weight: float = Field(default=0.1, ge=0.0, le=2.0)
    supcon_temp: float = Field(default=0.07, gt=0.0, le=1.0)


class FinetuneConfig(StrictModel):
    """ModernBERT-base + LoRA string classifier (Role C / Role B)."""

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


class TextConfig(StrictModel):
    """Production Modality-2 string encoder settings (v1.1.0: fine-tuned MiniLM 22.7M; ModernBERT kept for A8/E1)."""

    production_backbone: Literal["minilm", "modernbert"] = "minilm"
    model_dir: Path = Path("models/all-minilm-l6-v2")
    embed_dim: int = Field(default=384, ge=32, le=2048)
    max_length: int = Field(default=64, ge=8, le=512)
    unfreeze_layers: int = Field(default=2, ge=0, le=12)
    lr: float = Field(default=5e-4, gt=0.0, lt=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0, lt=1.0)
    warmup_frac: float = Field(default=0.1, gt=0.0, lt=1.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    batch_size: int = Field(default=32, ge=1, le=512)
    epochs: int = Field(default=6, ge=1, le=50)
    patience: int = Field(default=2, ge=1)
    evals_per_epoch: int = Field(default=3, ge=1)
    modernbert_dir: Path = Path("models/modernbert-base")


class OodConfig(StrictModel):
    """Deep kNN OOD detector settings (v1.1.0: Stage-1 [z_conn || z_img] 512-d cosine kNN)."""

    space: Literal["stage1_concat", "fused"] = "stage1_concat"
    k: int = Field(default=20, ge=1, le=200)
    metric: Literal["cosine", "euclidean"] = "cosine"
    dual_mode: bool = False


class TriageConfig(StrictModel):
    """Open-world decision cascade invariants (v1.1.0/v1.2.0: monotonic raw-space text + normal-argmax guard)."""

    require_normal_argmax: bool = True
    tau_text_high_space: Literal["raw", "prior_adjusted"] = "raw"
    tau_text_high: float = Field(default=0.90, ge=0.0, le=1.01)
    tau_text_high_max_benign_fpr: float = Field(default=0.003, ge=0.0, le=0.1)


class DecoupledFusionConfig(StrictModel):
    """Stage-2 frozen-encoder fusion + Deep kNN OOD settings (Role B)."""

    d_model: int = Field(default=256, ge=32, le=1024)
    text_dim: int = Field(default=384, ge=32, le=2048)
    n_layers: int = Field(default=2, ge=1, le=8)
    n_heads: int = Field(default=4, ge=1, le=16)
    ffn: int = Field(default=512, ge=64, le=4096)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    p_drop_text: float = Field(default=0.25, ge=0.0, le=1.0)
    p_drop_img: float = Field(default=0.15, ge=0.0, le=1.0)
    lr: float = Field(default=5e-4, gt=0.0, lt=1.0)
    weight_decay: float = Field(default=1e-2, ge=0.0, lt=1.0)
    batch_size: int = Field(default=64, ge=1, le=1024)
    epochs: int = Field(default=20, ge=1, le=200)
    tau_la: float = Field(default=1.0, ge=0.0, le=2.0)
    knn_k: int = Field(default=20, ge=1, le=200)
    knn_metric: Literal["cosine", "euclidean"] = "cosine"
    dual_mode_knn: bool = True
    hybrid_fallback: bool = False

    @model_validator(mode="after")
    def _heads(self) -> DecoupledFusionConfig:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        return self


class Tier1Config(StrictModel):
    """Tier-1 fast recall screener MLP + hard beacon/string bypass guard (Role B)."""

    n_features: int = Field(default=32, ge=8, le=256)
    hidden_dims: list[int] = Field(default_factory=lambda: [256, 128], min_length=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    lr: float = Field(default=1e-3, gt=0.0, lt=1.0)
    weight_decay: float = Field(default=1e-2, ge=0.0, lt=1.0)
    batch_size: int = Field(default=64, ge=1, le=1024)
    epochs: int = Field(default=20, ge=1, le=200)
    min_known_recall: float = Field(default=0.995, gt=0.5, le=1.0)
    min_lofo_recall: float = Field(default=0.990, gt=0.5, le=1.0)
    periodicity_bypass_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    bypass_uncached_strings: bool = True


class CalibrationConfig(StrictModel):
    """Sign-verified prior-shift recovery and L2-regularised Bias+Temperature scaling (Role A)."""

    tau_la: float = Field(default=1.0, ge=0.0, le=2.0)
    l2_bias: float = Field(default=1e-2, ge=0.0, le=10.0)
    cv_folds: int = Field(default=5, ge=2, le=20)
    max_ece_regression: float = Field(default=0.002, ge=0.0, le=0.5)
    ece_bins: int = Field(default=15, ge=5, le=50)


class CostScenario(StrictModel):
    """Asymmetric cost weights for one operational scenario (D-COST-V2)."""

    missed_attack: float = Field(ge=0.0)
    benign_to_anomalous: float = Field(ge=0.0)
    benign_to_malicious: float = Field(ge=0.0)
    wrong_family_attack: float = Field(ge=0.0)
    attack_to_anomalous: float = Field(ge=0.0)


class CostScenariosConfig(StrictModel):
    """Primary (S1) and sensitivity (S0, S2, S3, S4) asymmetric cost scenarios (Role A)."""

    primary: Literal["S0", "S1", "S2", "S3", "S4"] = "S1"
    S0: CostScenario = Field(
        default_factory=lambda: CostScenario(
            missed_attack=50.0,
            benign_to_anomalous=2.0,
            benign_to_malicious=1.0,
            wrong_family_attack=1.0,
            attack_to_anomalous=0.5,
        )
    )
    S1: CostScenario = Field(
        default_factory=lambda: CostScenario(
            missed_attack=50.0,
            benign_to_anomalous=1.0,
            benign_to_malicious=3.0,
            wrong_family_attack=1.0,
            attack_to_anomalous=0.5,
        )
    )
    S2: CostScenario = Field(
        default_factory=lambda: CostScenario(
            missed_attack=200.0,
            benign_to_anomalous=2.0,
            benign_to_malicious=3.0,
            wrong_family_attack=1.0,
            attack_to_anomalous=0.5,
        )
    )
    S3: CostScenario = Field(
        default_factory=lambda: CostScenario(
            missed_attack=20.0,
            benign_to_anomalous=4.0,
            benign_to_malicious=5.0,
            wrong_family_attack=1.5,
            attack_to_anomalous=1.0,
        )
    )
    S4: CostScenario = Field(
        default_factory=lambda: CostScenario(
            missed_attack=50.0,
            benign_to_anomalous=1.0,
            benign_to_malicious=3.0,
            wrong_family_attack=0.5,
            attack_to_anomalous=0.5,
        )
    )

    def get(self, name: str | None = None) -> CostScenario:
        """Return the named cost scenario (defaults to ``self.primary``)."""
        key = name or self.primary
        if key not in ("S0", "S1", "S2", "S3", "S4"):
            raise KeyError(f"unknown cost scenario {key!r}")
        return getattr(self, key)


class MonitoringConfig(StrictModel):
    """Operational 6-signal drift monitor thresholds (Role C)."""

    baseline_file: Path = Path("outputs/monitoring/site_baseline.json")
    rolling_window: int = Field(default=50, ge=5, le=1000)
    psi_bins: int = Field(default=10, ge=4, le=50)
    psi_warn: float = Field(default=0.10, gt=0.0)
    psi_crit: float = Field(default=0.25, gt=0.0)
    ood_rate_warn: float = Field(default=0.04, gt=0.0, lt=1.0)
    ood_rate_crit: float = Field(default=0.08, gt=0.0, lt=1.0)
    view_drop_warn: float = Field(default=0.15, gt=0.0, lt=1.0)
    view_drop_crit: float = Field(default=0.30, gt=0.0, lt=1.0)
    cannot_assess_warn: float = Field(default=0.01, gt=0.0, lt=1.0)
    cannot_assess_crit: float = Field(default=0.05, gt=0.0, lt=1.0)
    override_rate_warn: float = Field(default=0.10, gt=0.0, lt=1.0)
    override_rate_crit: float = Field(default=0.20, gt=0.0, lt=1.0)
    latency_p95_warn_ms: float = Field(default=1500.0, gt=0.0)
    latency_p95_crit_ms: float = Field(default=2000.0, gt=0.0)

    @model_validator(mode="after")
    def _check_thresholds(self) -> MonitoringConfig:
        pairs = (
            ("psi", self.psi_warn, self.psi_crit),
            ("ood_rate", self.ood_rate_warn, self.ood_rate_crit),
            ("view_drop", self.view_drop_warn, self.view_drop_crit),
            ("cannot_assess", self.cannot_assess_warn, self.cannot_assess_crit),
            ("override_rate", self.override_rate_warn, self.override_rate_crit),
            ("latency_p95_ms", self.latency_p95_warn_ms, self.latency_p95_crit_ms),
        )
        for name, warn, crit in pairs:
            if warn > crit:
                raise ValueError(f"monitoring {name} warn ({warn}) must be <= crit ({crit})")
        return self


class RetrievalConfig(StrictModel):
    """Frozen all-MiniLM-L6-v2 evidence retrieval over ATT&CK v19.2 and confirmed cases (Role C)."""

    model_dir: Path = Path("models/all-minilm-l6-v2")
    techniques_file: Path = Path("data/reference/attack_v19_2_techniques.json")
    index_file: Path = Path("checkpoints/release/attack_index.npz")
    top_k: int = Field(default=3, ge=1, le=10)
    max_length: int = Field(default=128, ge=16, le=512)


class PipelineConfig(StrictModel):
    """Runtime settings; decision thresholds come from validation (thresholds.json)."""

    thresholds_file: Path
    benign_false_escalation_budget: float = Field(gt=0.0, lt=0.5)
    string_extra_budget: float = Field(ge=0.0, lt=0.5)
    benign_fpr_bootstrap_quantile: float = Field(default=0.90, gt=0.5, lt=1.0)
    text_length_beta_grid: list[float] = Field(
        default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0], min_length=1
    )
    max_input_bytes: int = Field(gt=0)
    min_events_to_assess: int = Field(ge=1)
    attack_version: str

    @model_validator(mode="after")
    def _check(self) -> PipelineConfig:
        if self.string_extra_budget >= self.benign_false_escalation_budget:
            raise ValueError(
                "string_extra_budget is a share of benign_false_escalation_budget and must be smaller"
            )
        return self


class EvalConfig(StrictModel):
    """Evaluation settings shared by every model (Role A)."""

    bootstrap_resamples: int = Field(ge=100, le=100_000)
    ece_bins: int = Field(ge=5, le=50)
    ci_level: float = Field(gt=0.5, lt=1.0)
    costs: dict[
        Literal["missed_attack", "benign_to_anomalous", "false_malicious", "attack_to_anomalous"], float
    ]
    latency_windows: int = Field(ge=10)


class Config(StrictModel):
    """Root configuration (configs/default.toml)."""

    seed: int = Field(ge=0)
    scratch_seeds: list[int] = Field(default_factory=lambda: [7, 19, 42, 73, 101], min_length=1)
    finetune_seeds: list[int] = Field(default_factory=lambda: [7, 19, 42], min_length=1)
    threads: int = Field(ge=1, le=256)
    paths: Paths
    data: DataConfig
    ledger: LedgerConfig
    strings: StringsConfig
    scratch: ScratchConfig
    traffic_image: TrafficImageConfig = Field(default_factory=TrafficImageConfig)
    text: TextConfig = Field(default_factory=TextConfig)
    finetune: FinetuneConfig
    fusion: DecoupledFusionConfig = Field(default_factory=DecoupledFusionConfig)
    ood: OodConfig = Field(default_factory=OodConfig)
    triage: TriageConfig = Field(default_factory=TriageConfig)
    tier1: Tier1Config = Field(default_factory=Tier1Config)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    cost_scenarios: CostScenariosConfig = Field(default_factory=CostScenariosConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    pipeline: PipelineConfig
    evaluation: EvalConfig

    @model_validator(mode="after")
    def _check_cross_sections(self) -> Config:
        if any(v < 0 for v in self.strings.per_source.values()):
            raise ValueError("strings.per_source counts must be non-negative")
        total_strings = sum(self.strings.per_source.values())
        if total_strings != self.ledger.strings:
            raise ValueError(
                f"sum(strings.per_source) ({total_strings}) must equal ledger.strings ({self.ledger.strings})"
            )
        return self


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
