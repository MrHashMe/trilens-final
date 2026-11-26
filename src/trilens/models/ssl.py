"""Self-supervised pretraining (MEM & Masked Patch), Logit-Adjusted CE, SupCon loss, and SWA/EMA averaging.

Hard Invariant I2 compliance:
- Every SSL pretraining entrypoint explicitly strips labels (``assert y is None``) and calls
  ``ledger.require("windows", window_ids)`` when ``ssl_external_unlabelled=False`` (the default).
- Logit-Adjusted CE enforces ``class_weights is None`` (or all-ones) whenever ``tau_la > 0`` so calibration
  prior-shift recovery ``z_adj = z + tau_la * log(pi) - log(w)`` is exact (Spec §5.2, I6).
"""

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from safetensors.torch import save_file
from torch import nn

from trilens.data.dataset import collate
from trilens.data.ledger import Ledger
from trilens.data.windows import BIN_IDX, CONT_IDX
from trilens.models.conn import ConnTransformer
from trilens.models.image import TrafficImageCNN
from trilens.utils.config import Config
from trilens.utils.seed import make_repeatable


def assert_unlabelled(y: object) -> None:
    """Guard enforcing that SSL pretraining never receives labels (Invariant I2)."""
    if y is not None:
        raise AssertionError("SSL pretraining MUST strip labels (expected y=None)")


def logit_adjusted_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    log_prior: torch.Tensor | None = None,
    tau_la: float = 0.0,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Logit-Adjusted Cross-Entropy ``CE(z + tau_la * log(pi), y)`` (Menon et al. 2021, Spec §5.1–§5.2).

    Enforces ``class_weights is None`` (or all-ones) whenever ``tau_la > 0`` so double-compensation never occurs.
    """
    ls = float(label_smoothing)
    if tau_la > 0.0:
        if class_weights is not None and not torch.allclose(class_weights, torch.ones_like(class_weights)):
            raise ValueError("class_weights must be 1.0 (or None) whenever tau_la > 0")
        if log_prior is None:
            raise ValueError("log_prior is required when tau_la > 0")
        adj = logits + float(tau_la) * log_prior.to(device=logits.device, dtype=logits.dtype)
        return F.cross_entropy(adj, targets, label_smoothing=ls)
    return F.cross_entropy(logits, targets, weight=class_weights, label_smoothing=ls)


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Multi-class Focal Loss ``(1 - p_t)^gamma * CE`` (for OFAT loss sweep Spec §7.2)."""
    ce = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** float(gamma)) * ce).mean()


def _length_bucket_batches(
    lengths: np.ndarray, batch_size: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Shuffled length-bucketed batches limiting attention padding overhead by ~15-20x."""
    perm = rng.permutation(len(lengths))
    chunk = batch_size * 20
    out: list[np.ndarray] = []
    for i in range(0, len(perm), chunk):
        part = perm[i : i + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        out += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    return [out[i] for i in rng.permutation(len(out))]


def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Supervised Contrastive Loss over L2-normalized embeddings ``features [B, D]`` (Khosla et al. 2020).

    Returns ``0.0`` cleanly when a batch contains no same-class positive pairs.
    """
    b = features.shape[0]
    if b < 2:
        return features.new_tensor(0.0)
    z = F.normalize(features, dim=-1)
    sim = (z @ z.T) / float(temperature)
    # Subtract row max for numerical stability.
    eye = torch.eye(b, dtype=torch.bool, device=features.device)
    sim = sim - sim.masked_fill(eye, -1e9).max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim) * (~eye).to(sim.dtype)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-12))

    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return features.new_tensor(0.0)
    mean_log_pos = (pos_mask.to(log_prob.dtype) * log_prob).sum(dim=1)[valid] / pos_counts[valid].to(
        log_prob.dtype
    )
    return -mean_log_pos.mean()


class SWAWeightAverager:
    """Running average of model weights over the final 30% of training epochs (Spec §5.1)."""

    def __init__(self, model: nn.Module) -> None:
        """Initialize empty weight accumulator matching ``model``."""
        self.avg_state: dict[str, torch.Tensor] | None = None
        self.count = 0
        self._model_cls = type(model)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Incorporate current ``model.state_dict()`` into the running average."""
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if self.avg_state is None:
            self.avg_state = state
            self.count = 1
            return
        self.count += 1
        alpha = 1.0 / self.count
        for k, v in state.items():
            if v.is_floating_point():
                self.avg_state[k].mul_(1.0 - alpha).add_(v, alpha=alpha)
            else:
                self.avg_state[k].copy_(v)

    def apply_to(self, model: nn.Module) -> nn.Module:
        """Load averaged weights into ``model`` (no-op if never updated)."""
        if self.avg_state is not None:
            model.load_state_dict(copy.deepcopy(self.avg_state), strict=True)
        return model


class _MEMReconHead(nn.Module):
    """Temporary Masked Event Modeling decoder (discarded after SSL pretraining)."""

    def __init__(self, d_model: int, n_features: int) -> None:
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_features))

    def forward(self, h_ev: torch.Tensor) -> torch.Tensor:
        """Project masked event token states back to normalized event feature space."""
        return self.head(h_ev)


def pretrain_conn_mem(
    cfg: Config,
    model: ConnTransformer,
    events: list[np.ndarray],
    context: np.ndarray,
    window_ids: list[str],
    y: object = None,
    epochs: int = 10,
    mask_prob: float = 0.15,
    seed: int | None = None,
    out_path: Path | None = None,
) -> dict[str, float]:
    """Masked Event Modeling (MEM) SSL pretraining for ``ConnTransformer`` strictly on unlabelled train windows.

    Args:
        cfg: Validated configuration.
        model: ``ConnTransformer`` (already initialized with continuous-only train normalizer).
        events: List of train event matrices ``[T_i, F]``.
        context: Train context matrix ``[N, C]``.
        window_ids: Canonical window IDs (checked against the 10k ledger when ``ssl_external_unlabelled=False``).
        y: MUST be ``None`` (hard Invariant I2 assertion).
        epochs: SSL pretraining epochs (default 10).
        mask_prob: Fraction of valid events masked per window (default 0.15).
        seed: Random seed override.
        out_path: Optional safetensors path to save pretrained backbone weights.

    Returns:
        Summary metrics dict (``ssl_loss_first``, ``ssl_loss_last``, ``epochs``, ``seconds``).
    """
    assert_unlabelled(y)
    if not getattr(cfg.ledger, "ssl_external_unlabelled", False):
        Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", window_ids)
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)

    sc = cfg.scratch
    n_f = int(model.arch["n_features"])
    d_model = int(model.arch["d_model"])
    max_events = int(model.arch["max_events"])
    recon = _MEMReconHead(d_model, n_f)
    params = list(model.parameters()) + list(recon.parameters())
    opt = torch.optim.AdamW(params, lr=sc.lr, weight_decay=sc.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(events) / sc.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * steps_per_epoch), eta_min=1e-5
    )

    c_idx = [i for i in CONT_IDX if i < n_f]
    b_idx = [i for i in BIN_IDX if i < n_f]
    lengths = np.array([len(e) for e in events])
    rng = np.random.default_rng(s)
    t0 = time.time()
    losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        recon.train()
        total_loss, n_batches = 0.0, 0
        for idx in _length_bucket_batches(lengths, sc.batch_size, rng):
            x, pad, _ = collate([events[i] for i in idx], context[idx], max_events)
            valid = ~pad
            rand = torch.rand(pad.shape)
            masked = valid & (rand < mask_prob)
            # Guarantee at least one masked position per window with >= 2 events.
            need = (masked.sum(dim=1) == 0) & (valid.sum(dim=1) >= 2)
            if need.any():
                for row_i in torch.nonzero(need, as_tuple=False).flatten().tolist():
                    valid_cols = torch.nonzero(valid[row_i], as_tuple=False).flatten()
                    pick = valid_cols[int(rng.integers(0, len(valid_cols)))]
                    masked[row_i, pick] = True
            if not masked.any():
                continue

            _, h_ev = model.encode_events(x, pad, masked_positions=masked, mask_token=recon.mask_token)
            pred = recon(h_ev)[masked]
            target_norm = model.normalize_events(x)[masked]
            target_raw = x[masked]

            loss = pred.new_tensor(0.0)
            if c_idx:
                loss = loss + F.smooth_l1_loss(pred[:, c_idx], target_norm[:, c_idx])
            if b_idx:
                loss = loss + F.binary_cross_entropy_with_logits(
                    pred[:, b_idx], target_raw[:, b_idx].clamp(0.0, 1.0)
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, sc.grad_clip)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            n_batches += 1
        ep_loss = total_loss / max(n_batches, 1)
        losses.append(ep_loss)
        logger.bind(run="ssl_conn", epoch=epoch, ssl_loss=round(ep_loss, 5)).info("SSL MEM epoch")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out_path))
    return {
        "ssl_loss_first": float(losses[0]) if losses else 0.0,
        "ssl_loss_last": float(losses[-1]) if losses else 0.0,
        "epochs": float(epochs),
        "seconds": float(time.time() - t0),
    }


def pretrain_image_masked_patch(
    cfg: Config,
    model: TrafficImageCNN,
    rasters: np.ndarray,
    window_ids: list[str],
    y: object = None,
    epochs: int = 8,
    mask_ratio: float = 0.20,
    seed: int | None = None,
    out_path: Path | None = None,
) -> dict[str, float]:
    """Optional Masked-Patch SSL pretraining for ``TrafficImageCNN`` Branch A (``assert y is None``)."""
    assert_unlabelled(y)
    if not getattr(cfg.ledger, "ssl_external_unlabelled", False):
        Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", window_ids)
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)

    decoder = nn.Sequential(
        nn.Conv2d(192, 64, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Upsample(size=(60, 32), mode="bilinear", align_corners=False),
        nn.Conv2d(64, 3, kernel_size=3, padding=1),
    )
    params = list(model.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.scratch.lr, weight_decay=cfg.scratch.weight_decay)
    rng = np.random.default_rng(s)
    t0 = time.time()
    losses: list[float] = []
    bs = cfg.scratch.batch_size

    for epoch in range(1, epochs + 1):
        model.train()
        decoder.train()
        perm = rng.permutation(len(rasters))
        total_loss, n_batches = 0.0, 0
        for start in range(0, len(perm), bs):
            idx = perm[start : start + bs]
            x = torch.from_numpy(rasters[idx]).float()
            # 12 x 8 grid of 5x4 patches covering 60x32 cleanly.
            patch_mask = (torch.rand(len(idx), 1, 12, 8) < mask_ratio).float()
            pixel_mask = patch_mask.repeat_interleave(5, dim=2).repeat_interleave(4, dim=3)
            masked_x = x * (1.0 - pixel_mask)
            recon = decoder(model.encode_raster_map(masked_x))
            denom = pixel_mask.sum().clamp(min=1.0) * 3.0
            loss = (F.smooth_l1_loss(recon, x, reduction="none") * pixel_mask).sum() / denom
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.scratch.grad_clip)
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        ep_loss = total_loss / max(n_batches, 1)
        losses.append(ep_loss)
        logger.bind(run="ssl_image", epoch=epoch, ssl_loss=round(ep_loss, 5)).info("SSL Masked-Patch epoch")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out_path))
    return {
        "ssl_loss_first": float(losses[0]) if losses else 0.0,
        "ssl_loss_last": float(losses[-1]) if losses else 0.0,
        "epochs": float(epochs),
        "seconds": float(time.time() - t0),
    }
