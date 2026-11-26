"""Dual-Branch 2D Vision & Temporal-Spectral Traffic Encoder (Modality 3, ~0.58M scratch pure PyTorch).

Replaces the broken EdgeGNN stub with an inductive, identity-free 2D vision modality built from 100% raw
window records before 256-event subsampling:
- Branch A (``3 x 60 x 32`` raster): 4-stage 2D ResNet -> ``h_raster in R^192``, plus an explicit
  outbound-vs-inbound byte-asymmetry & byte-rate global summary MLP -> ``h_asym in R^32`` (exposing
  high-volume direct-IP exfiltration without diluting Ch1 asymmetry across spatial pooling).
- Branch B (``2 x 300`` 1s series, BOTH ``count_s`` and ``bytes_s`` channels active):
  - ``2 x 60 x 32`` 2-channel STFT 3-layer 2D ConvNet -> ``h_stft in R^32``.
  - Global 300s normalized lag-autocorrelation (lags 1..150) & non-DC rFFT (150 bins) over BOTH
    ``count_s`` and ``bytes_s`` (600-d) 2-layer MLP -> ``h_period in R^32``.
- Branch Fusion: ``[h_raster(192) || h_stft(32) || h_period(32) || h_asym(32)] -> z_img in R^256`` +
  6-class head + SupCon projector.
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import Field
from safetensors.torch import load_file, save_file
from torch import nn

from trilens.data.traffic_image import AUTOCORR_SIGMA, N_AUTOCORR_LAGS
from trilens.utils.config import StrictModel


class ImageSidecar(StrictModel):
    """JSON sidecar for a ``TrafficImageCNN`` checkpoint."""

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


class ResBlock2d(nn.Module):
    """Standard 2-conv residual block for small channel widths."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        """Build a 2D residual block with optional spatial stride and 1x1 projection shortcut."""
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_ch)
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual block."""
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class BottleneckResBlock2d(nn.Module):
    """Parameter-efficient bottleneck 2D residual block keeping TrafficImageCNN near ~0.52M total params."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int, stride: int = 2) -> None:
        """Build a 1x1 -> 3x3 -> 1x1 residual block."""
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_ch)
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bottleneck residual block."""
        h = F.gelu(self.bn1(self.conv1(x)))
        h = F.gelu(self.bn2(self.conv2(h)))
        h = self.bn3(self.conv3(h))
        return F.gelu(h + self.skip(x))


class TrafficImageCNN(nn.Module):
    """Dual-Branch 2D ResNet + 2-ch 1s STFT ConvNet + 2-ch 300s Periodicity + Asymmetry MLP (~0.58M scratch)."""

    def __init__(
        self,
        n_classes: int = 6,
        d_model: int = 256,
        dropout: float = 0.1,
        supcon_dim: int = 128,
    ) -> None:
        """Build the Dual-Branch Modality-3 encoder."""
        super().__init__()
        self.arch = {"n_classes": n_classes, "d_model": d_model, "dropout": dropout, "supcon_dim": supcon_dim}

        # Branch A: 4-stage 2D ResNet on (3 x 60 x 32) -> h_raster in R^192.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage1 = ResBlock2d(32, 32, stride=1)  # 60 x 32
        self.stage2 = ResBlock2d(32, 64, stride=2)  # 30 x 16
        self.stage3 = BottleneckResBlock2d(64, 64, 128, stride=2)  # 15 x 8
        self.stage4 = BottleneckResBlock2d(128, 96, 192, stride=2)  # 8 x 4
        self.raster_proj = nn.Sequential(nn.Linear(384, 192), nn.LayerNorm(192), nn.GELU())

        # Branch A2: explicit outbound-vs-inbound byte-asymmetry & bytes_s global summary -> h_asym in R^64.
        # Keep trailing activation un-normalized so sustained >100KB outbound uploads preserve OOD geometry.
        self.asym_mlp = nn.Sequential(
            nn.Linear(16, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        # Orthogonal residual skip for sustained >100KB outbound volume asymmetry (zero on routine/inbound traffic).
        self.asym_skip = nn.Linear(4, d_model, bias=False)
        nn.init.orthogonal_(self.asym_skip.weight, gain=6.0)

        # Branch B1: 2-channel (count_s, bytes_s) (2 x 60 x 32) STFT 3-layer 2D ConvNet -> h_stft in R^32.
        self.register_buffer("hann_window", torch.hann_window(64), persistent=False)
        radius = int(math.ceil(3.0 * AUTOCORR_SIGMA))
        k = torch.arange(-radius, radius + 1, dtype=torch.float32)
        gauss = torch.exp(-0.5 * (k / AUTOCORR_SIGMA) ** 2)
        gauss = gauss / gauss.sum()
        self.register_buffer("smooth_kernel", gauss.view(1, 1, -1), persistent=False)

        self.stft_cnn = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )

        # Branch B2: 2-channel (count_s & bytes_s) 300s ACF (2x150) + non-DC rFFT (2x150) -> 600-d MLP -> R^32.
        self.period_mlp = nn.Sequential(
            nn.Linear(600, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # Branch fusion: [h_raster(192) || h_stft(32) || h_period(32) || h_asym(64)] = 320 -> z_img in R^256.
        self.fuse = nn.Sequential(nn.Linear(320, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.head = nn.Linear(d_model, n_classes)
        self.supcon_proj = nn.Sequential(
            nn.Linear(d_model, supcon_dim),
            nn.GELU(),
            nn.Linear(supcon_dim, supcon_dim),
        )

    def extract_stft(self, series: torch.Tensor) -> torch.Tensor:
        """Compute 2-channel ``[B, 2, 60, 32]`` log-magnitude STFT over BOTH ``count_s`` and ``bytes_s``."""
        s = series.float()
        b, c, t = s.shape
        s_flat = s.reshape(b * c, t)
        s_c = s_flat - s_flat.mean(dim=-1, keepdim=True)
        # center=True on length 300, n_fft=64, hop_length=5 yields (B*C, 33 freq, 61 frames).
        stft = torch.stft(
            s_c,
            n_fft=64,
            hop_length=5,
            window=self.hann_window.to(device=series.device, dtype=torch.float32),
            center=True,
            return_complex=True,
        )
        # Drop DC bin 0 (leaving 32 freq bins) and trailing frame 60 (leaving 60 frames) -> (B, 2, 60, 32).
        sub = stft[:, 1:, :60]
        mag = torch.sqrt(sub.real.square() + sub.imag.square() + 1e-12).log1p()
        return mag.transpose(1, 2).reshape(b, c, 60, 32)

    def extract_periodicity(self, series: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 2-channel ``(R_a [B, 2, 150], rfft_log_mag [B, 2, 150])`` over ``count_s`` and ``bytes_s``."""
        s = series.float()
        b, c, t = s.shape
        s_flat = s.reshape(b * c, t)
        pad = self.smooth_kernel.shape[-1] // 2
        s_smooth = F.conv1d(
            s_flat.unsqueeze(1),
            self.smooth_kernel.to(device=series.device, dtype=torch.float32),
            padding=pad,
        ).squeeze(1)
        s_c = s_smooth - s_smooth.mean(dim=-1, keepdim=True)
        energy = (s_c * s_c).sum(dim=-1, keepdim=True)
        spec = torch.fft.rfft(s_c, n=1024, dim=-1)
        acf = torch.fft.irfft(spec * torch.conj(spec), n=1024, dim=-1)[:, 1 : N_AUTOCORR_LAGS + 1]
        active = (s_flat > 0.0).sum(dim=-1, keepdim=True) >= 2
        r_a = torch.where((energy > 1e-8) & active, acf / energy.clamp(min=1e-8), torch.zeros_like(acf))
        r_a = r_a.clamp(-1.0, 1.0).reshape(b, c, N_AUTOCORR_LAGS)

        # Full-window raw centered rFFT -> 151 bins (0..150); drop DC bin 0 -> exact 150 non-DC bins per channel.
        raw_c = s_flat - s_flat.mean(dim=-1, keepdim=True)
        raw_spec = torch.fft.rfft(raw_c, dim=-1)[:, 1:151]
        rfft_mag = torch.sqrt(raw_spec.real.square() + raw_spec.imag.square() + 1e-12).log1p()
        return r_a, rfft_mag.reshape(b, c, 150)

    def extract_asymmetry_summary(self, raster: torch.Tensor, series: torch.Tensor) -> torch.Tensor:
        """Extract 16-d identity-free byte-asymmetry and ``bytes_s`` global summary vector ``[B, 16]``.

        Strictly X6 IP/port/clock-invariant. Final 4 entries capture sustained ``>100KB`` outbound upload
        asymmetry cleanly separating direct-IP exfiltration (``U9``/``P3``) from inbound downloads (``U2``).
        """
        r = raster.float()
        active = (r[:, 0] > 0.0).to(r.dtype)  # [B, 60, 32]
        denom = active.sum(dim=(-2, -1)).clamp(min=1.0)
        ch1 = r[:, 1]  # byte asymmetry in [-1, +1] (+ = outbound upload, - = inbound download)
        ch2 = r[:, 2]  # failure rate in [0, 1]

        ch1_mean = (ch1 * active).sum(dim=(-2, -1)) / denom
        ch1_pos_mean = (F.relu(ch1) * active).sum(dim=(-2, -1)) / denom
        ch1_neg_mean = (F.relu(-ch1) * active).sum(dim=(-2, -1)) / denom
        ch1_max = ch1.amax(dim=(-2, -1))
        ch1_min = ch1.amin(dim=(-2, -1))
        # Buckets 30 & 31 are bytes:10KB_100KB and bytes:>100KB (direct outbound exfiltration signal).
        ch1_high_byte_out = F.relu(ch1[:, :, 30:32]).mean(dim=(-2, -1))
        ch1_gt100k_out_frac = (ch1[:, :, 31] > 0.25).to(r.dtype).mean(dim=-1)
        ch2_fail_mean = (ch2 * active).sum(dim=(-2, -1)) / denom

        b_ser = series[:, 1, :].float()  # log1p(bytes_s) [B, 300]
        b_mean = b_ser.mean(dim=-1) / 20.0
        b_max = b_ser.amax(dim=-1) / 20.0
        b_var = ((b_ser - b_ser.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1)
        b_std = torch.sqrt(b_var + 1e-12) / 10.0
        b_active = (b_ser > 0.0).to(b_ser.dtype).mean(dim=-1)

        # v1.2 sustained outbound >100KB asymmetry features (0.0 on routine & inbound Windows Update traffic).
        ch1_gt100k_out_mean = F.relu(ch1[:, :, 31]).mean(dim=-1)
        ch1_gt100k_in_mean = F.relu(-ch1[:, :, 31]).mean(dim=-1)
        out_sustained_mag = F.relu(ch1_gt100k_out_mean - 0.05)
        out_sustained_frac = F.relu(ch1_gt100k_out_frac - 0.05)
        out_vs_in_ratio = out_sustained_mag / (out_sustained_mag + ch1_gt100k_in_mean + 0.10)
        high_byte_out_vol = (F.relu(ch1[:, :, 30:32]) * r[:, 0, :, 30:32]).sum(dim=(-2, -1))
        out_sustained_vol = F.relu(high_byte_out_vol - 0.25) / 2.0

        return torch.stack(
            [
                ch1_mean,
                ch1_pos_mean,
                ch1_neg_mean,
                ch1_max,
                ch1_min,
                ch1_high_byte_out,
                ch1_gt100k_out_frac,
                ch2_fail_mean,
                b_mean,
                b_max,
                b_std,
                b_active,
                out_sustained_mag,
                out_sustained_frac,
                out_vs_in_ratio,
                out_sustained_vol,
            ],
            dim=-1,
        )

    def encode_raster_map(self, raster: torch.Tensor) -> torch.Tensor:
        """Run Branch A 4-stage ResNet returning spatial feature map ``[B, 192, 8, 4]`` (also used by SSL)."""
        h = self.stem(raster)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return self.stage4(h)

    def embed(self, raster: torch.Tensor, series: torch.Tensor) -> torch.Tensor:
        """Window embedding ``z_img [B, 256]`` fusing Branch A raster + asymmetry + Branch B 2-ch STFT & periodicity."""
        fmap = self.encode_raster_map(raster)
        h_avg = fmap.mean(dim=(-2, -1))
        h_max = fmap.amax(dim=(-2, -1))
        h_raster = self.raster_proj(torch.cat([h_avg, h_max], dim=-1))

        asym_feats = self.extract_asymmetry_summary(raster, series)
        h_asym = self.asym_mlp(asym_feats)

        stft_in = self.extract_stft(series)
        h_stft = self.stft_cnn(stft_in).flatten(1)

        r_a, rfft_mag = self.extract_periodicity(series)
        h_period = self.period_mlp(torch.cat([r_a.flatten(1), rfft_mag.flatten(1)], dim=-1))

        z_base = self.fuse(torch.cat([h_raster, h_stft, h_period, h_asym], dim=-1))
        return z_base + self.asym_skip(asym_feats[:, 12:16])

    def forward_with_embed(
        self,
        raster: torch.Tensor,
        series: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logits [B, C], z_img [B, D], p_supcon [B, supcon_dim] L2-normed)``."""
        z = self.embed(raster, series)
        logits = self.head(z)
        p_supcon = F.normalize(self.supcon_proj(z), dim=-1)
        return logits, z, p_supcon

    def forward(self, raster: torch.Tensor, series: torch.Tensor) -> torch.Tensor:
        """Class logits ``[B, n_classes]``."""
        return self.head(self.embed(raster, series))

    def save(self, path: Path, extra: dict[str, object]) -> None:
        """Persist weights (safetensors) and validated ``ImageSidecar`` JSON."""
        meta = ImageSidecar.model_validate({"arch": self.arch, **extra})
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(path))
        path.with_suffix(".json").write_text(meta.model_dump_json(indent=1), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> tuple[TrafficImageCNN, ImageSidecar]:
        """Strictly restore ``TrafficImageCNN`` in eval mode and its validated sidecar."""
        meta = ImageSidecar.model_validate_json(path.with_suffix(".json").read_text(encoding="utf-8"))
        model = cls(**meta.arch)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.eval(), meta
