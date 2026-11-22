"""Conn-sequence Transformer, trained from random initialisation (the from-scratch model).

Input: up to ``max_events`` event feature rows of one host-window plus window context. The normaliser (mean/std
fitted on train events only) lives in buffers, so a checkpoint carries its own preprocessing.
"""

from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from safetensors.torch import load_file, save_file
from torch import nn

from trilens.utils.config import ScratchConfig, StrictModel


class ConnSidecar(StrictModel):
    """JSON sidecar of a conn checkpoint: architecture, label space, feature order and provenance."""

    arch: dict[str, int | float]
    classes: list[str] = Field(min_length=2)
    features: list[str] = Field(min_length=1)
    context: list[str] = Field(min_length=1)
    epoch: int = Field(ge=0)
    val_macro_f1: float = Field(ge=0.0, le=1.0)
    config_hash: str


class ConnTransformer(nn.Module):
    """Pre-LN Transformer encoder over a window's events with a CLS token; context is fused before the head."""

    def __init__(self, n_features: int, n_context: int, n_classes: int, d_model: int, n_layers: int, n_heads: int,
                 ffn: int, dropout: float, max_events: int) -> None:
        """Build the network (random init; ``torch.manual_seed`` must be set by the caller)."""
        super().__init__()
        self.arch = {"n_features": n_features, "n_context": n_context, "n_classes": n_classes, "d_model": d_model,
                     "n_layers": n_layers, "n_heads": n_heads, "ffn": ffn, "dropout": dropout,
                     "max_events": max_events}
        self.register_buffer("ev_mu", torch.zeros(n_features))
        self.register_buffer("ev_sd", torch.ones(n_features))
        self.register_buffer("ctx_mu", torch.zeros(n_context))
        self.register_buffer("ctx_sd", torch.ones(n_context))
        self.inp = nn.Linear(n_features, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Embedding(max_events + 1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ffn, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.ctx = nn.Linear(n_context, d_model)
        self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d_model, n_classes))
        nn.init.normal_(self.cls, std=0.02)

    @classmethod
    def from_config(cls, cfg: ScratchConfig, n_features: int, n_context: int, n_classes: int,
                    max_events: int) -> ConnTransformer:
        """Build from the validated scratch config."""
        return cls(n_features, n_context, n_classes, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.ffn, cfg.dropout,
                   max_events)

    def set_normaliser(self, ev_mu: np.ndarray, ev_sd: np.ndarray, ctx_mu: np.ndarray, ctx_sd: np.ndarray) -> None:
        """Install train-split statistics (std floored so constant features stay finite)."""
        for name, v in (("ev_mu", ev_mu), ("ev_sd", np.maximum(ev_sd, 1e-6)), ("ctx_mu", ctx_mu),
                        ("ctx_sd", np.maximum(ctx_sd, 1e-6))):
            getattr(self, name).copy_(torch.as_tensor(v, dtype=torch.float32))

    def embed(self, x: torch.Tensor, pad: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Window embedding [B, 2*d_model]: CLS output concatenated with the projected context."""
        b, t, _ = x.shape
        h = self.inp((x - self.ev_mu) / self.ev_sd)
        h = torch.cat([self.cls.expand(b, 1, -1), h], dim=1) + self.pos(torch.arange(t + 1, device=x.device))
        mask = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), pad], dim=1)
        h = self.norm(self.encoder(h, src_key_padding_mask=mask))
        return torch.cat([h[:, 0], self.ctx((ctx - self.ctx_mu) / self.ctx_sd)], dim=-1)

    def forward(self, x: torch.Tensor, pad: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Class logits [B, n_classes]."""
        return self.head(self.embed(x, pad, ctx))

    def save(self, path: Path, extra: dict[str, object]) -> None:
        """Write weights (safetensors) and a validated JSON sidecar (`ConnSidecar`) with architecture and provenance."""
        meta = ConnSidecar.model_validate({"arch": self.arch, **extra})
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(path))
        path.with_suffix(".json").write_text(meta.model_dump_json(indent=1), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> tuple[ConnTransformer, ConnSidecar]:
        """Load weights strictly (any missing or unexpected key raises) and return (model in eval mode, sidecar)."""
        meta = ConnSidecar.model_validate_json(path.with_suffix(".json").read_text(encoding="utf-8"))
        model = cls(**meta.arch)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.eval(), meta
