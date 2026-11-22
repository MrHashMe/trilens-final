"""Typed, instantiable stubs for the final-stage components (untrained at the intermediate milestone).

Each is a real ``nn.Module`` with the proposal's shape so the parameter table is computed, not copied, and Role B
can train them behind the same interfaces. Frozen pretrained extras (MiniLM retrieval, Toto) are not downloaded
yet; their sizes are listed as published figures in the parameter table and marked as such.
"""

import torch
from torch import nn


class Tier1MLP(nn.Module):
    """Tier-1 recall screener on single connection records (64 -> 512 -> 256 -> 1)."""

    def __init__(self, n_in: int = 64) -> None:
        """Build the screener."""
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attack logit per record [N]."""
        return self.net(x).squeeze(-1)


class EdgeGNN(nn.Module):
    """E-GraphSAGE-style encoder over the host graph (2 layers x 256): edges carry connection features."""

    def __init__(self, n_edge: int = 95, d: int = 256, layers: int = 2) -> None:
        """Build the message-passing layers."""
        super().__init__()
        self.edge = nn.Linear(n_edge, d)
        self.layers = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(layers))

    def forward(self, edge_feats: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
        """Node embeddings [n_nodes, d] from mean-aggregated incoming edge messages."""
        msg = self.edge(edge_feats)
        h = torch.zeros(n_nodes, msg.shape[1], dtype=msg.dtype)
        for layer in self.layers:
            agg = torch.zeros_like(h).index_add_(0, dst, msg + h[src])
            deg = torch.zeros(n_nodes, dtype=msg.dtype).index_add_(0, dst, torch.ones_like(dst, dtype=msg.dtype))
            h = torch.relu(layer(torch.cat([h, agg / deg.clamp(min=1).unsqueeze(-1)], dim=-1)))
        return h


class FusionHead(nn.Module):
    """Fusion Transformer (2 x 256) over per-view embeddings with learned 'absent' tokens and per-view heads."""

    def __init__(self, n_views: int = 3, d: int = 256, n_classes: int = 6, ffn: int = 1024) -> None:
        """Build the fusion encoder, absent tokens and heads."""
        super().__init__()
        self.absent = nn.Parameter(torch.zeros(n_views, d))
        self.view_type = nn.Embedding(n_views, d)
        layer = nn.TransformerEncoderLayer(d, 8, ffn, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.view_heads = nn.ModuleList(nn.Linear(d, n_classes) for _ in range(n_views))
        self.head = nn.Linear(d, n_classes)

    def forward(self, views: torch.Tensor, present: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse views [B,V,d] given presence flags [B,V]; returns (fused logits [B,C], per-view logits [B,V,C])."""
        v = torch.where(present.unsqueeze(-1), views, self.absent.expand_as(views))
        h = self.encoder(v + self.view_type.weight)
        per_view = torch.stack([hd(h[:, i]) for i, hd in enumerate(self.view_heads)], dim=1)
        return self.head(h.mean(dim=1)), per_view


PUBLISHED_SIZES = {  # frozen pretrained models not instantiated at this milestone (published parameter counts)
    "all-MiniLM-L6-v2 (frozen, ATT&CK retrieval)": 22_713_216,
    "Toto-Open-Base-1.0 (stretch, frozen)": 151_000_000,
}
