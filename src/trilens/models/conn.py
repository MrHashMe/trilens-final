"""Conn-sequence Transformer (Modality 1), trained from random init with SSL + SupCon + Logit-Adjusted CE.

Fixes the intermediate +1,000,000-sigma normalizer bug by partitioning event features into continuous
(``CONT_IDX``: standardized window-weighted with ``sd_floor=0.1`` and clipped to ``[-10, 10]``) vs binary/one-hot
(``BIN_IDX``: kept raw in ``[0, 1]``). Replaces discrete positional embeddings with continuous sinusoidal
relative-time encodings of ``(rel_t, log1p(true_dt))``, fuses ``[CLS || mean || max || attn_pool]`` with an
on-the-fly masked neural summary MLP (zero augmentation bypass!), and outputs ``z_conn in R^256`` plus a 6-class
head and L2-normalized SupCon projector.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field
from safetensors.torch import load_file, save_file
from torch import nn

from trilens.data.windows import CONT_IDX, LOG_DT_IDX, REL_T_IDX, event_feature_names
from trilens.utils.config import ScratchConfig, StrictModel

NORMALISER_SD_FLOOR = 0.1
NORMALISER_CLIP = 10.0


class ConnSidecar(StrictModel):
    """JSON sidecar of a conn checkpoint: architecture, label space, feature order, and calibration provenance."""

    arch: dict[str, int | float]
    classes: list[str] = Field(min_length=2)
    features: list[str] = Field(min_length=1)
    context: list[str] = Field(min_length=1)
    epoch: int = Field(ge=0)
    val_macro_f1: float = Field(ge=0.0, le=1.0)
    config_hash: str
    seed: int = 7
    tau_la: float = 0.0
    log_prior: list[float] | None = None
    class_weights: list[float] | None = None
    val_selection_score: float | None = None


class ContinuousTimeEncoding(nn.Module):
    """Continuous sinusoidal relative-time encoder over ``(rel_t in [0, 1], log1p(true_dt) >= 0)``."""

    def __init__(self, d_model: int) -> None:
        """Build multi-frequency Fourier basis and linear projection into ``d_model``."""
        super().__init__()
        if d_model < 8 or d_model % 4 != 0:
            raise ValueError(f"d_model must be a multiple of 4 and >= 8, got {d_model}")
        n_freq = d_model // 4
        # Log-spaced frequencies covering 1 cycle/window up to fine sub-second bursts.
        freqs_rel = torch.exp(torch.linspace(0.0, math.log(64.0), n_freq)) * (2.0 * math.pi)
        freqs_dt = torch.exp(torch.linspace(0.0, math.log(32.0), n_freq))
        self.register_buffer("freqs_rel", freqs_rel)
        self.register_buffer("freqs_dt", freqs_dt)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, rel_t: torch.Tensor, log_dt: torch.Tensor) -> torch.Tensor:
        """Encode ``rel_t [B, T]`` and ``log_dt [B, T]`` into ``[B, T, d_model]``."""
        ang_r = rel_t.unsqueeze(-1) * self.freqs_rel
        ang_d = log_dt.unsqueeze(-1) * self.freqs_dt
        feats = torch.cat([torch.sin(ang_r), torch.cos(ang_r), torch.sin(ang_d), torch.cos(ang_d)], dim=-1)
        return self.proj(feats)


def fit_window_weighted_stats(
    events: list[np.ndarray],
    context: np.ndarray,
    cont_idx: tuple[int, ...] = CONT_IDX,
    sd_floor: float = NORMALISER_SD_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute window-weighted continuous-only normalization statistics from training windows.

    Each window receives equal weight ``1 / N`` so 256-event attack floods do not drown out 7-event normal
    windows. Only ``cont_idx`` columns (and their corresponding ``mean/max/std`` summary positions) plus
    ``context`` are standardized; all binary/one-hot columns stay at ``mu=0, sd=1``.

    Args:
        events: List of training ``[T_i, F]`` event feature matrices.
        context: ``[N, C]`` training context matrix.
        cont_idx: Continuous column indices in the event feature matrix.
        sd_floor: Minimum standard deviation floor (default ``0.1``).

    Returns:
        ``(ev_mu, ev_sd, ctx_mu, ctx_sd, sum_mu, sum_sd)`` as float32 numpy arrays.
    """
    n_f = events[0].shape[1]
    c_idx = [i for i in cont_idx if i < n_f]
    ev_mu = np.zeros(n_f, dtype=np.float32)
    ev_sd = np.ones(n_f, dtype=np.float32)

    if c_idx:
        per_win_mean = np.stack([e[:, c_idx].mean(axis=0) for e in events], axis=0).astype(np.float64)
        mu_c = per_win_mean.mean(axis=0)
        per_win_sq = np.stack([((e[:, c_idx] - mu_c) ** 2).mean(axis=0) for e in events], axis=0).astype(
            np.float64
        )
        sd_c = np.maximum(np.sqrt(per_win_sq.mean(axis=0)), sd_floor)
        ev_mu[c_idx] = mu_c.astype(np.float32)
        ev_sd[c_idx] = sd_c.astype(np.float32)

    ctx_mu = context.mean(axis=0).astype(np.float32)
    ctx_sd = np.maximum(context.std(axis=0), sd_floor).astype(np.float32)

    # Summary vector layout: [mean(F), max(F), std(F)] -> 3 * n_f columns.
    summaries = np.stack([np.concatenate([e.mean(0), e.max(0), e.std(0)]) for e in events], axis=0).astype(
        np.float64
    )
    sum_mu = np.zeros(3 * n_f, dtype=np.float32)
    sum_sd = np.ones(3 * n_f, dtype=np.float32)
    sum_c_idx = [off * n_f + i for off in range(3) for i in c_idx]
    if sum_c_idx:
        sum_mu[sum_c_idx] = summaries[:, sum_c_idx].mean(axis=0).astype(np.float32)
        sum_sd[sum_c_idx] = np.maximum(summaries[:, sum_c_idx].std(axis=0), sd_floor).astype(np.float32)
    return ev_mu, ev_sd, ctx_mu, ctx_sd, sum_mu, sum_sd


class ConnTransformer(nn.Module):
    """Pre-LN Transformer over window events with continuous relative-time encoding & clean neural summary MLP."""

    def __init__(
        self,
        n_features: int,
        n_context: int,
        n_classes: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        ffn: int,
        dropout: float,
        max_events: int,
        supcon_dim: int = 128,
    ) -> None:
        """Build the network (random init; ``torch.manual_seed`` must be set by the caller)."""
        super().__init__()
        self.arch = {
            "n_features": n_features,
            "n_context": n_context,
            "n_classes": n_classes,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "ffn": ffn,
            "dropout": dropout,
            "max_events": max_events,
            "supcon_dim": supcon_dim,
        }
        cont_mask = torch.zeros(n_features, dtype=torch.bool)
        for i in CONT_IDX:
            if i < n_features:
                cont_mask[i] = True
        sum_cont_mask = torch.cat([cont_mask, cont_mask, cont_mask], dim=0)

        self.register_buffer("cont_mask", cont_mask)
        self.register_buffer("sum_cont_mask", sum_cont_mask)
        self.register_buffer("ev_mu", torch.zeros(n_features))
        self.register_buffer("ev_sd", torch.ones(n_features))
        self.register_buffer("ctx_mu", torch.zeros(n_context))
        self.register_buffer("ctx_sd", torch.ones(n_context))
        self.register_buffer("sum_mu", torch.zeros(3 * n_features))
        self.register_buffer("sum_sd", torch.ones(3 * n_features))

        self.inp = nn.Linear(n_features, d_model)
        self.time_enc = ContinuousTimeEncoding(d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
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

        # Multi-pooling: [CLS || mean || max || attn_pool] -> d_model.
        self.attn_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1)
        )
        self.seq_proj = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())

        # Clean neural summary + context + external outbound byte-asymmetry branch (computed on-the-fly!).
        fnames = event_feature_names()
        self._idx_log_ob = fnames.index("log_orig_bytes") if "log_orig_bytes" in fnames else -1
        self._idx_log_rb = fnames.index("log_resp_bytes") if "log_resp_bytes" in fnames else -1
        self._idx_has_dns = fnames.index("has_dns") if "has_dns" in fnames else -1
        self._idx_resp_priv = fnames.index("resp_private") if "resp_private" in fnames else -1

        self.sum_mlp = nn.Sequential(
            nn.Linear(3 * n_features + n_context + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.embed_proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
        # Orthogonal residual skip for sustained external no-DNS >100KB outbound uploads (0.0 on routine/inbound).
        self.ext_asym_skip = nn.Linear(2, d_model, bias=False)
        nn.init.orthogonal_(self.ext_asym_skip.weight, gain=5.0)
        self.head = nn.Linear(d_model, n_classes)
        self.supcon_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, supcon_dim),
        )
        nn.init.normal_(self.cls, std=0.02)

    @classmethod
    def from_config(
        cls,
        cfg: ScratchConfig,
        n_features: int,
        n_context: int,
        n_classes: int,
        max_events: int,
    ) -> ConnTransformer:
        """Build from the validated scratch config."""
        return cls(
            n_features,
            n_context,
            n_classes,
            cfg.d_model,
            cfg.n_layers,
            cfg.n_heads,
            cfg.ffn,
            cfg.dropout,
            max_events,
        )

    def set_normaliser(
        self,
        ev_mu: np.ndarray,
        ev_sd: np.ndarray,
        ctx_mu: np.ndarray,
        ctx_sd: np.ndarray,
        sum_mu: np.ndarray | None = None,
        sum_sd: np.ndarray | None = None,
        sd_floor: float = NORMALISER_SD_FLOOR,
    ) -> None:
        """Install train-split statistics for continuous columns only; binary/one-hot cols stay raw in [0, 1]."""
        cm = self.cont_mask.cpu().numpy()
        ev_mu_c = np.zeros_like(ev_mu, dtype=np.float32)
        ev_sd_c = np.ones_like(ev_sd, dtype=np.float32)
        ev_mu_c[cm] = np.asarray(ev_mu, dtype=np.float32)[cm]
        ev_sd_c[cm] = np.maximum(np.asarray(ev_sd, dtype=np.float32)[cm], sd_floor)
        self.ev_mu.copy_(torch.from_numpy(ev_mu_c))
        self.ev_sd.copy_(torch.from_numpy(ev_sd_c))

        self.ctx_mu.copy_(torch.as_tensor(ctx_mu, dtype=torch.float32))
        self.ctx_sd.copy_(torch.as_tensor(np.maximum(ctx_sd, sd_floor), dtype=torch.float32))

        if sum_mu is not None and sum_sd is not None:
            scm = self.sum_cont_mask.cpu().numpy()
            s_mu_c = np.zeros_like(sum_mu, dtype=np.float32)
            s_sd_c = np.ones_like(sum_sd, dtype=np.float32)
            s_mu_c[scm] = np.asarray(sum_mu, dtype=np.float32)[scm]
            s_sd_c[scm] = np.maximum(np.asarray(sum_sd, dtype=np.float32)[scm], sd_floor)
            self.sum_mu.copy_(torch.from_numpy(s_mu_c))
            self.sum_sd.copy_(torch.from_numpy(s_sd_c))

    def fit_normaliser(
        self,
        events: list[np.ndarray],
        context: np.ndarray,
        sd_floor: float = NORMALISER_SD_FLOOR,
    ) -> None:
        """Fit and install window-weighted continuous-only normalization stats from train windows."""
        stats = fit_window_weighted_stats(events, context, sd_floor=sd_floor)
        self.set_normaliser(*stats, sd_floor=sd_floor)

    def normalize_events(self, x: torch.Tensor) -> torch.Tensor:
        """Standardize continuous features with clip ``[-10, 10]``; keep binary/one-hot features raw in ``[0, 1]``."""
        cont_norm = ((x - self.ev_mu) / self.ev_sd).clamp(-NORMALISER_CLIP, NORMALISER_CLIP)
        bin_raw = x.clamp(0.0, 1.0)
        return torch.where(self.cont_mask, cont_norm, bin_raw)

    def _compute_normalized_summary(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """Compute masked ``[mean, max, std]`` directly from live ``(x, pad)`` and normalize continuous stats only."""
        valid = (~pad).unsqueeze(-1).to(x.dtype)
        count = valid.sum(dim=1).clamp(min=1.0)
        mean = (x * valid).sum(dim=1) / count
        x_masked = x.masked_fill(pad.unsqueeze(-1), -1e9)
        mx = x_masked.max(dim=1).values
        mx = torch.where(valid.sum(dim=1) > 0, mx, torch.zeros_like(mx))
        var = (((x - mean.unsqueeze(1)) ** 2) * valid).sum(dim=1) / count
        sd = torch.sqrt(var.clamp(min=1e-12)) * (var > 1e-12).to(x.dtype)
        summary = torch.cat([mean, mx, sd], dim=-1)
        s_cont = ((summary - self.sum_mu) / self.sum_sd).clamp(-NORMALISER_CLIP, NORMALISER_CLIP)
        s_bin = summary.clamp(0.0, 1.0)
        return torch.where(self.sum_cont_mask, s_cont, s_bin)

    def encode_events(
        self,
        x: torch.Tensor,
        pad: torch.Tensor,
        masked_positions: torch.Tensor | None = None,
        mask_token: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the Pre-LN Transformer encoder and return ``(h_cls [B, D], h_ev [B, T, D])``."""
        b, t, n_f = x.shape
        x_norm = self.normalize_events(x)
        h_ev = self.inp(x_norm)
        if masked_positions is not None and mask_token is not None:
            h_ev = torch.where(masked_positions.unsqueeze(-1), mask_token.expand(b, t, -1), h_ev)
        rel_t = x[:, :, REL_T_IDX].clamp(0.0, 1.0) if REL_T_IDX < n_f else torch.zeros(b, t, device=x.device)
        log_dt = (
            x[:, :, LOG_DT_IDX].clamp(min=0.0) if LOG_DT_IDX < n_f else torch.zeros(b, t, device=x.device)
        )
        h_ev = h_ev + self.time_enc(rel_t, log_dt)

        h = torch.cat([self.cls.expand(b, 1, -1), h_ev], dim=1)
        mask = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), pad], dim=1)
        h = self.norm(self.encoder(h, src_key_padding_mask=mask))
        return h[:, 0], h[:, 1:]

    def _compute_ext_outbound_summary(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """Compute 4-d X6-invariant external no-DNS outbound byte-asymmetry summary on-the-fly from ``(x, pad)``.

        Returns ``[log_ext_orig_nodns, ext_outbound_ratio, ext_big_out_frac, ext_asym_intensity]`` of shape
        ``[B, 4]``. Strictly invariant to IP renumbering (preserving RFC1918 locality), ephemeral ports, and clock.
        """
        b, _, n_f = x.shape
        needed = (self._idx_log_ob, self._idx_log_rb, self._idx_has_dns, self._idx_resp_priv)
        if any(idx < 0 or idx >= n_f for idx in needed):
            return x.new_zeros((b, 4))
        valid = ~pad
        count = valid.sum(dim=1).to(x.dtype).clamp(min=1.0)
        log_ob = x[:, :, self._idx_log_ob].clamp(0.0, 22.0)
        log_rb = x[:, :, self._idx_log_rb].clamp(0.0, 22.0)
        ext_nodns = valid & (x[:, :, self._idx_resp_priv] < 0.5) & (x[:, :, self._idx_has_dns] < 0.5)
        ext_f = ext_nodns.to(x.dtype)
        ext_orig_sum = (torch.expm1(log_ob) * ext_f).sum(dim=1)
        ext_resp_sum = (torch.expm1(log_rb) * ext_f).sum(dim=1)

        log_ext_orig = torch.log1p(ext_orig_sum.clamp(min=0.0)) / 20.0
        ext_out_ratio = ext_orig_sum / (ext_orig_sum + ext_resp_sum + 1.0)
        big_out = ext_nodns & (log_ob > 11.5) & (log_ob > log_rb + 2.0)
        ext_big_out_frac = big_out.to(x.dtype).sum(dim=1) / count
        ext_asym_intensity = log_ext_orig * ext_out_ratio * ext_big_out_frac
        return torch.stack([log_ext_orig, ext_out_ratio, ext_big_out_frac, ext_asym_intensity], dim=-1)

    def embed(self, x: torch.Tensor, pad: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Window embedding ``z_conn [B, d_model]`` (``R^256``)."""
        h_cls, h_ev = self.encode_events(x, pad)
        valid = (~pad).unsqueeze(-1).to(h_ev.dtype)
        count = valid.sum(dim=1).clamp(min=1.0)
        h_mean = (h_ev * valid).sum(dim=1) / count
        h_max = h_ev.masked_fill(pad.unsqueeze(-1), -1e9).max(dim=1).values
        h_max = torch.where(valid.sum(dim=1) > 0, h_max, torch.zeros_like(h_max))
        attn_logits = self.attn_gate(h_ev).squeeze(-1).masked_fill(pad, -1e9)
        attn_w = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        h_attn = (h_ev * attn_w).sum(dim=1)
        seq_vec = self.seq_proj(torch.cat([h_cls, h_mean, h_max, h_attn], dim=-1))

        sum_norm = self._compute_normalized_summary(x, pad)
        ctx_norm = ((ctx - self.ctx_mu) / self.ctx_sd).clamp(-NORMALISER_CLIP, NORMALISER_CLIP)
        ext_asym = self._compute_ext_outbound_summary(x, pad)
        sum_vec = self.sum_mlp(torch.cat([sum_norm, ctx_norm, ext_asym], dim=-1))
        z_base = self.embed_proj(torch.cat([seq_vec, sum_vec], dim=-1))
        sustained_exfil = F.relu(ext_asym[:, 2:4] - 0.15)
        return z_base + self.ext_asym_skip(sustained_exfil)

    def forward_with_embed(
        self,
        x: torch.Tensor,
        pad: torch.Tensor,
        ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logits [B, C], z_conn [B, D], p_supcon [B, supcon_dim] L2-normed)`` in one pass."""
        z = self.embed(x, pad, ctx)
        logits = self.head(z)
        p_supcon = F.normalize(self.supcon_proj(z), dim=-1)
        return logits, z, p_supcon

    def forward(self, x: torch.Tensor, pad: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Class logits ``[B, n_classes]``."""
        return self.head(self.embed(x, pad, ctx))

    def save(self, path: Path, extra: dict[str, object]) -> None:
        """Write weights (safetensors) and validated ``ConnSidecar`` JSON."""
        meta = ConnSidecar.model_validate({"arch": self.arch, **extra})
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(path))
        path.with_suffix(".json").write_text(meta.model_dump_json(indent=1), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> tuple[ConnTransformer, ConnSidecar]:
        """Load weights strictly (any missing or unexpected key raises) and return ``(model.eval(), sidecar)``."""
        meta = ConnSidecar.model_validate_json(path.with_suffix(".json").read_text(encoding="utf-8"))
        model = cls(**meta.arch)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.eval(), meta
