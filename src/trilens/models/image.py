"""Dual-Branch 2D Vision & Temporal-Spectral Traffic Encoder (Modality 3, ~0.52M scratch pure PyTorch).

Replaces the broken EdgeGNN stub with an inductive, identity-free 2D vision modality built from 100% raw
window records before 256-event subsampling:
- Branch A (``3 x 60 x 32`` raster): 4-stage 2D ResNet -> ``h_raster in R^192``.
- Branch B (``2 x 300`` 1s series): exact ``1 x 60 x 32`` STFT 3-layer 2D ConvNet -> ``h_stft in R^32`` plus
  global 300s normalized lag-autocorrelation (lags 1..150) & non-DC rFFT (150 bins) 2-layer MLP ->
  ``h_period in R^32`` (exposing 90 +/- 4s C2 beacons).
- Branch Fusion: ``[h_raster(192) || h_stft(32) || h_period(32)] -> z_img in R^256`` + 6-class head + SupCon.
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
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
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
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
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
    """Dual-Branch 2D ResNet + 1s STFT ConvNet + 300s Global Periodicity MLP (~0.52M scratch params)."""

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

        # Branch B1: exact (1 x 60 x 32) STFT 3-layer 2D ConvNet -> h_stft in R^32.
        self.register_buffer("hann_window", torch.hann_window(64), persistent=False)
        radius = int(math.ceil(3.0 * AUTOCORR_SIGMA))
        k = torch.arange(-radius, radius + 1, dtype=torch.float32)
        gauss = torch.exp(-0.5 * (k / AUTOCORR_SIGMA) ** 2)
        gauss = gauss / gauss.sum()
        self.register_buffer("smooth_kernel", gauss.view(1, 1, -1), persistent=False)

        self.stft_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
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

        # Branch B2: 300s global lag-autocorrelation (150) + non-DC rFFT (150) -> 300-d MLP -> h_period in R^32.
        self.period_mlp = nn.Sequential(
            nn.Linear(300, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # Branch fusion -> z_img in R^256 + classification head + SupCon projector.
        self.fuse = nn.Sequential(nn.Linear(256, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.head = nn.Linear(d_model, n_classes)
        self.supcon_proj = nn.Sequential(
            nn.Linear(d_model, supcon_dim),
            nn.GELU(),
            nn.Linear(supcon_dim, supcon_dim),
        )

    def extract_stft(self, series: torch.Tensor) -> torch.Tensor:
        """Compute exact ``[B, 1, 60, 32]`` log-magnitude STFT from ``series [B, 2, 300]`` (Spec §3.2)."""
        a = series[:, 0, :].float()
        a_c = a - a.mean(dim=-1, keepdim=True)
        # center=True on length 300, n_fft=64, hop_length=5 yields (B, 33 freq, 61 frames).
        stft = torch.stft(
            a_c,
            n_fft=64,
            hop_length=5,
            window=self.hann_window.to(device=series.device, dtype=torch.float32),
            center=True,
            return_complex=True,
        )
        # Drop DC bin 0 (leaving 32 freq bins) and trailing frame 60 (leaving 60 frames) -> (B, 1, 60, 32).
        mag = stft[:, 1:, :60].abs().log1p().transpose(1, 2).unsqueeze(1)
        return mag

    def extract_periodicity(self, series: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(R_a [B, 150], rfft_log_mag [B, 150])`` from 1s arrival series ``series [B, 2, 300]``."""
        a = series[:, 0, :].float()
        pad = self.smooth_kernel.shape[-1] // 2
        a_s = F.conv1d(a.unsqueeze(1), self.smooth_kernel.to(device=series.device, dtype=torch.float32), padding=pad)
        a_s = a_s.squeeze(1)
        a_c = a_s - a_s.mean(dim=-1, keepdim=True)
        energy = (a_c * a_c).sum(dim=-1, keepdim=True)
        spec = torch.fft.rfft(a_c, n=1024, dim=-1)
        acf = torch.fft.irfft(spec * torch.conj(spec), n=1024, dim=-1)[:, 1: N_AUTOCORR_LAGS + 1]
        active = (a > 0.0).sum(dim=-1, keepdim=True) >= 2
        r_a = torch.where((energy > 1e-8) & active, acf / energy.clamp(min=1e-8), torch.zeros_like(acf))
        r_a = r_a.clamp(-1.0, 1.0)

        # Full-window raw centered rFFT -> 151 bins (0..150); drop DC bin 0 -> exact 150 non-DC bins.
        raw_c = a - a.mean(dim=-1, keepdim=True)
        rfft_mag = torch.fft.rfft(raw_c, dim=-1)[:, 1:151].abs().log1p()
        return r_a, rfft_mag

    def encode_raster_map(self, raster: torch.Tensor) -> torch.Tensor:
        """Run Branch A 4-stage ResNet returning spatial feature map ``[B, 192, 8, 4]`` (also used by SSL)."""
        h = self.stem(raster)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return self.stage4(h)

    def embed(self, raster: torch.Tensor, series: torch.Tensor) -> torch.Tensor:
        """Window embedding ``z_img [B, 256]`` fusing Branch A raster + Branch B STFT & periodicity."""
        fmap = self.encode_raster_map(raster)
        h_avg = fmap.mean(dim=(-2, -1))
        h_max = fmap.amax(dim=(-2, -1))
        h_raster = self.raster_proj(torch.cat([h_avg, h_max], dim=-1))

        stft_in = self.extract_stft(series)
        h_stft = self.stft_cnn(stft_in).flatten(1)

        r_a, rfft_mag = self.extract_periodicity(series)
        h_period = self.period_mlp(torch.cat([r_a, rfft_mag], dim=-1))

        return self.fuse(torch.cat([h_raster, h_stft, h_period], dim=-1))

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
