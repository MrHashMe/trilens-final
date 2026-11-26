"""Strict Stage-2 Decoupled Multimodal Fusion Module (Spec §3.3, §3.4).

Anti-co-adaptation invariant: Stage-1 encoders (ConnTransformer, ModernBERT+LoRA, TrafficImageCNN) and their
unimodal heads are trained independently and frozen (``requires_grad=False``) BEFORE Stage 2 runs.
``DecoupledFusionModule`` consumes ONLY detached Stage-1 embeddings ``(z_conn in R^256, z_text_raw in R^768,
z_img in R^256)`` plus presence flags ``present in {0, 1}^3``, projects ``z_text_raw`` (768->256) strictly inside
Stage 2, substitutes learned ``[ABSENT]_v`` tokens for missing views, applies structured modality dropout during
training (so ``m=[1, 0, 1]`` matches conn-only UWF-ZeekData24), and produces ``(logits_fused, z_fused)``.

Also provides ``JointFusionAblation`` strictly for Ablation A4 (proving decoupled > joint on unseen disagreement).
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import Field
from safetensors.torch import load_file, save_file
from torch import nn

from trilens.utils.config import StrictModel


class FusionSidecar(StrictModel):
    """JSON sidecar for a ``DecoupledFusionModule`` checkpoint."""

    arch: dict[str, int | float]
    classes: list[str] = Field(min_length=2)
    epoch: int = Field(ge=0)
    val_macro_f1: float = Field(ge=0.0, le=1.0)
    config_hash: str
    seed: int = 7
    tau_la: float = 0.0
    log_prior: list[float] | None = None
    class_weights: list[float] | None = None
    val_selection_score: float | None = None


def assert_encoders_frozen(*modules: nn.Module | None) -> None:
    """Verify every parameter of every Stage-1 encoder/head is frozen (``requires_grad=False``).

    Raises:
        RuntimeError: If any Stage-1 parameter still has ``requires_grad=True``.
    """
    for mod in modules:
        if mod is None:
            continue
        unfrozen = [name for name, p in mod.named_parameters() if p.requires_grad]
        if unfrozen:
            raise RuntimeError(
                f"Anti-co-adaptation violation: Stage-1 module {type(mod).__name__} has {len(unfrozen)} "
                f"unfrozen parameters (e.g. {unfrozen[:3]}). Freeze all Stage-1 encoders before Stage-2 fusion."
            )


def apply_modality_dropout(
    present: torch.Tensor,
    p_drop_text: float = 0.25,
    p_drop_img: float = 0.15,
    training: bool = True,
) -> torch.Tensor:
    """Apply structured modality dropout during Stage-2 training (never drops View 0 conn).

    Args:
        present: Boolean tensor ``[B, 3]`` for ``[conn, text, image]``.
        p_drop_text: Probability of dropping text when present (default 0.25, ensuring >= 25% ``[1, 0, 1]``).
        p_drop_img: Probability of dropping image when present (default 0.15).
        training: Only drop when ``True``.

    Returns:
        Boolean tensor ``[B, 3]`` with View 0 preserved.
    """
    if not training:
        return present
    out = present.clone()
    b = present.shape[0]
    if p_drop_text > 0.0:
        drop_t = torch.rand(b, device=present.device) < p_drop_text
        out[:, 1] = out[:, 1] & ~drop_t
    if p_drop_img > 0.0:
        drop_i = torch.rand(b, device=present.device) < p_drop_img
        out[:, 2] = out[:, 2] & ~drop_i
    return out


class DecoupledFusionModule(nn.Module):
    """Stage-2 Pre-Norm Fusion Transformer (2L x 256, h=4, FFN=512) with learned ``[ABSENT]_v`` tokens."""

    def __init__(
        self,
        d_conn: int = 256,
        d_text_raw: int = 384,
        d_img: int = 256,
        d_model: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        ffn: int = 512,
        n_classes: int = 6,
        dropout: float = 0.1,
        p_drop_text: float = 0.25,
        p_drop_img: float = 0.15,
    ) -> None:
        """Build the Stage-2 fusion transformer (zero Stage-1 gradient coupling)."""
        super().__init__()
        self.arch = {
            "d_conn": d_conn,
            "d_text_raw": d_text_raw,
            "d_img": d_img,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "ffn": ffn,
            "n_classes": n_classes,
            "dropout": dropout,
            "p_drop_text": p_drop_text,
            "p_drop_img": p_drop_img,
        }
        self.p_drop_text = p_drop_text
        self.p_drop_img = p_drop_img

        self.conn_proj = nn.Sequential(nn.Linear(d_conn, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.text_proj = nn.Sequential(nn.Linear(d_text_raw, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.img_proj = nn.Sequential(nn.Linear(d_img, d_model), nn.LayerNorm(d_model), nn.GELU())

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.absent = nn.Parameter(torch.zeros(3, d_model))
        self.view_type = nn.Embedding(3, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            ffn,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.embed_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, n_classes)

        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.absent, std=0.02)

    def forward(
        self,
        z_conn: torch.Tensor,
        z_text_raw: torch.Tensor,
        z_img: torch.Tensor,
        present: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse detached Stage-1 embeddings -> ``(logits_fused [B, C], z_fused [B, d_model] L2-normed)``.

        Args:
            z_conn: Detached ConnTransformer embeddings ``[B, d_conn]``.
            z_text_raw: Detached pooled ModernBERT CLS embeddings ``[B, d_text_raw]`` (zeros where absent).
            z_img: Detached TrafficImageCNN embeddings ``[B, d_img]``.
            present: Boolean presence mask ``[B, 3]`` for ``[conn, text, image]``.

        Returns:
            ``(logits_fused [B, n_classes], z_fused [B, d_model])`` where ``z_fused`` is L2-normalized.
        """
        # Enforce strict stop_grad barrier inside Stage 2 even if caller forgot .detach().
        v_conn = self.conn_proj(z_conn.detach())
        v_text = self.text_proj(z_text_raw.detach())
        v_img = self.img_proj(z_img.detach())
        views = torch.stack([v_conn, v_text, v_img], dim=1)  # [B, 3, D]

        eff_present = apply_modality_dropout(
            present.bool(),
            self.p_drop_text,
            self.p_drop_img,
            training=self.training,
        )
        absent_exp = self.absent.unsqueeze(0).expand_as(views)
        tokens = torch.where(eff_present.unsqueeze(-1), views, absent_exp) + self.view_type.weight.unsqueeze(
            0
        )

        b = views.shape[0]
        seq = torch.cat([self.cls_token.expand(b, 1, -1), tokens], dim=1)  # [B, 4, D]
        h = self.norm(self.encoder(seq))
        cls_out = h[:, 0]
        z_fused = F.normalize(self.embed_proj(cls_out), dim=-1)
        logits = self.head(cls_out)
        return logits, z_fused

    def save(self, path: Path, extra: dict[str, object]) -> None:
        """Persist weights (safetensors) and validated ``FusionSidecar`` JSON."""
        meta = FusionSidecar.model_validate({"arch": self.arch, **extra})
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(path))
        path.with_suffix(".json").write_text(meta.model_dump_json(indent=1), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> tuple[DecoupledFusionModule, FusionSidecar]:
        """Strictly restore ``DecoupledFusionModule`` in eval mode and its validated sidecar."""
        meta = FusionSidecar.model_validate_json(path.with_suffix(".json").read_text(encoding="utf-8"))
        model = cls(**meta.arch)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.eval(), meta


class JointFusionAblation(nn.Module):
    """Ablation-A4-only joint co-adapted fusion with matched LayerNorm/dropout/modality-dropout & post-fusion heads.

    Matches ``DecoupledFusionModule`` architecture capacity (LayerNorm+GELU view projections, structured modality
    dropout, Pre-LN Transformer, CLS + LayerNorm) so the ONLY variable in Ablation A4 is post-fusion vs pre-fusion
    per-view heads (isolating view co-adaptation cleanly without architectural confounds).
    """

    def __init__(
        self,
        d_conn: int = 256,
        d_text_raw: int = 384,
        d_img: int = 256,
        d_model: int = 256,
        n_classes: int = 6,
        dropout: float = 0.1,
        p_drop_text: float = 0.25,
        p_drop_img: float = 0.15,
    ) -> None:
        """Build the matched co-adapted ablation baseline."""
        super().__init__()
        self.arch = {
            "d_conn": d_conn,
            "d_text_raw": d_text_raw,
            "d_img": d_img,
            "d_model": d_model,
            "n_classes": n_classes,
            "dropout": dropout,
            "p_drop_text": p_drop_text,
            "p_drop_img": p_drop_img,
        }
        self.p_drop_text = p_drop_text
        self.p_drop_img = p_drop_img
        self.conn_proj = nn.Sequential(nn.Linear(d_conn, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.text_proj = nn.Sequential(nn.Linear(d_text_raw, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.img_proj = nn.Sequential(nn.Linear(d_img, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.absent = nn.Parameter(torch.zeros(3, d_model))
        self.view_type = nn.Embedding(3, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model,
            4,
            512,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.view_heads = nn.ModuleList(nn.Linear(d_model, n_classes) for _ in range(3))
        self.head = nn.Linear(d_model, n_classes)
        nn.init.normal_(self.absent, std=0.02)

    def forward(
        self,
        z_conn: torch.Tensor,
        z_text_raw: torch.Tensor,
        z_img: torch.Tensor,
        present: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(fused_logits [B, C], post_fusion_per_view_logits [B, 3, C])``."""
        views = torch.stack([self.conn_proj(z_conn), self.text_proj(z_text_raw), self.img_proj(z_img)], dim=1)
        eff_present = apply_modality_dropout(
            present.bool(),
            self.p_drop_text,
            self.p_drop_img,
            training=self.training,
        )
        v = torch.where(eff_present.unsqueeze(-1), views, self.absent.unsqueeze(0).expand_as(views))
        h = self.norm(self.encoder(v + self.view_type.weight.unsqueeze(0)))
        per_view = torch.stack([hd(h[:, i]) for i, hd in enumerate(self.view_heads)], dim=1)
        return self.head(h.mean(dim=1)), per_view
