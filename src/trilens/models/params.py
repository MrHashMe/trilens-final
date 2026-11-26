"""Programmatic parameter table computed strictly from instantiated modules, checked against course limits.

Invariant I4 limits:
- Largest single model <= 200M parameters.
- Aggregate from-scratch models <= 50M parameters (SUM of all scratch models, NOT per-model!).
- Aggregate pretrained + fine-tuned models <= 1B parameters.
- Every component must be genuinely instantiated (``count_source == "instantiated"``; zero stubs, zero published rows).
"""

from pathlib import Path

import polars as pl
from torch import nn

from trilens.data.windows import CONTEXT, event_feature_names
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import DecoupledFusionModule
from trilens.models.image import TrafficImageCNN
from trilens.models.tier1 import Tier1MLP
from trilens.utils.config import Config

LIMIT_MODEL = 200_000_000
LIMIT_PRETRAINED_TOTAL = 1_000_000_000
LIMIT_SCRATCH = 50_000_000


def count(m: nn.Module, trainable_only: bool = False) -> int:
    """Number of parameters (buffers excluded)."""
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)


def _minilm_dir(cfg: Config) -> Path:
    """Resolve pinned local ``all-MiniLM-L6-v2`` directory."""
    if hasattr(cfg, "retrieval"):
        return cfg.retrieval.model_dir
    return cfg.paths.models / "all-minilm-l6-v2"


def parameter_table(cfg: Config, include_pretrained: bool = True) -> pl.DataFrame:
    """Compute exact parameter counts from instantiated production modules (zero stubs, zero published rows)."""
    n_cls = 1 + len(cfg.data.known_families)
    h1 = cfg.tier1.hidden_dims[0] if len(cfg.tier1.hidden_dims) >= 1 else 256
    h2 = cfg.tier1.hidden_dims[1] if len(cfg.tier1.hidden_dims) >= 2 else 128
    tier1 = Tier1MLP(n_in=cfg.tier1.n_features, hidden1=h1, hidden2=h2, dropout=cfg.tier1.dropout)
    conn = ConnTransformer.from_config(
        cfg.scratch,
        len(event_feature_names()),
        len(CONTEXT),
        n_cls,
        cfg.data.max_events,
    )
    image = TrafficImageCNN(
        n_classes=n_cls, d_model=cfg.traffic_image.d_embed, dropout=cfg.traffic_image.dropout
    )
    fusion = DecoupledFusionModule(
        d_conn=cfg.scratch.d_model,
        d_text_raw=cfg.fusion.text_dim,
        d_img=cfg.traffic_image.d_embed,
        d_model=cfg.fusion.d_model,
        n_layers=cfg.fusion.n_layers,
        n_heads=cfg.fusion.n_heads,
        ffn=cfg.fusion.ffn,
        n_classes=n_cls,
        dropout=cfg.fusion.dropout,
        p_drop_text=cfg.fusion.p_drop_text,
        p_drop_img=cfg.fusion.p_drop_img,
    )
    rows = [
        ("Tier1MLP (32->256->128->1)", "scratch", "final", count(tier1), count(tier1, True), "instantiated"),
        (
            "ConnTransformer (4Lx256 + summary MLP)",
            "scratch",
            "final",
            count(conn),
            count(conn, True),
            "instantiated",
        ),
        (
            "TrafficImageCNN (Dual-Branch 2D + 2ch STFT/Autocorr + Asym)",
            "scratch",
            "final",
            count(image),
            count(image, True),
            "instantiated",
        ),
        (
            f"DecoupledFusionModule (2Lx256, {cfg.fusion.text_dim}->256, FFN=512)",
            "scratch",
            "final",
            count(fusion),
            count(fusion, True),
            "instantiated",
        ),
    ]
    if include_pretrained:
        from transformers import AutoModel
        from transformers.utils import logging as hf_logging

        backbone = getattr(getattr(cfg, "text", None), "production_backbone", "modernbert")
        if backbone == "minilm":
            from trilens.models.text import MiniLMTextClassifier

            ft_minilm = MiniLMTextClassifier(
                cfg.text.model_dir,
                unfreeze_layers=cfg.text.unfreeze_layers,
            )
            rows.append(
                (
                    f"all-MiniLM-L6-v2 (fine-tuned last-{cfg.text.unfreeze_layers}-layers + head, Modality 2)",
                    "pretrained+fine-tuned",
                    "final",
                    count(ft_minilm),
                    count(ft_minilm, True),
                    "instantiated",
                )
            )
        else:
            from trilens.models.text import build_lora

            lora = build_lora(cfg.finetune)
            rows.append(
                (
                    f"ModernBERT-base + LoRA (r={cfg.finetune.lora_r}, Wqkv) + head",
                    "pretrained+fine-tuned",
                    "final",
                    count(lora),
                    count(lora, True),
                    "instantiated",
                )
            )
        minilm_path = _minilm_dir(cfg)
        prev = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            minilm = AutoModel.from_pretrained(minilm_path.as_posix(), local_files_only=True)
        finally:
            hf_logging.set_verbosity(prev)
        for p in minilm.parameters():
            p.requires_grad_(False)
        rows.append(
            (
                "all-MiniLM-L6-v2 (frozen, ATT&CK v19.2 retrieval)",
                "pretrained (frozen)",
                "final",
                count(minilm),
                0,
                "instantiated",
            )
        )
    return pl.DataFrame(
        rows,
        schema={
            "component": pl.String,
            "kind": pl.String,
            "status": pl.String,
            "params": pl.Int64,
            "trainable": pl.Int64,
            "count_source": pl.String,
        },
        orient="row",
    )


def check_limits(table: pl.DataFrame) -> list[str]:
    """Verify all course parameter caps and instantiation invariants (empty list = compliant)."""
    problems: list[str] = []
    for r in table.iter_rows(named=True):
        if r["params"] > LIMIT_MODEL:
            problems.append(f"{r['component']}: {r['params']:,} > 200M")
        if r["count_source"] != "instantiated":
            problems.append(f"{r['component']}: count_source={r['count_source']!r} != 'instantiated'")
        if "stub" in str(r["status"]).lower():
            problems.append(f"{r['component']}: stub status not allowed ({r['status']})")

    scratch_total = int(table.filter(pl.col("kind") == "scratch")["params"].sum() or 0)
    if scratch_total > LIMIT_SCRATCH:
        problems.append(f"aggregate scratch total {scratch_total:,} > 50M")

    pretrained_total = int(table.filter(pl.col("kind") != "scratch")["params"].sum() or 0)
    if pretrained_total > LIMIT_PRETRAINED_TOTAL:
        problems.append(f"aggregate pretrained + fine-tuned total {pretrained_total:,} > 1B")

    return problems
