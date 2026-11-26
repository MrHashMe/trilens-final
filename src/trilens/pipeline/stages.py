"""Wired pipeline stage helpers connecting Tier-1, Modality-3 Image, Stage-2 Fusion, and Dual-Mode Deep kNN.

Replaces the intermediate NotImplementedError stubs with real production calls to ``Tier1MLP``,
``TrafficImageCNN``, ``DecoupledFusionModule``, and ``DeepKNN``.
"""

import numpy as np
import torch

from trilens.models.fusion import DecoupledFusionModule
from trilens.models.image import TrafficImageCNN
from trilens.models.ood import DeepKNN, stage1_concat_embeddings
from trilens.models.tier1 import (
    Tier1MLP,
    detect_outbound_upload_nodns,
    extract_tier1_features,
    tier1_should_escalate,
)


@torch.inference_mode()
def tier1_gate(
    model: Tier1MLP,
    events: list[np.ndarray],
    context: np.ndarray,
    periodicity_peak: np.ndarray,
    window_strings: list[list[str]],
    gamma_t1: float,
    benign_string_cache: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Tier-1 MLP with hard uncached-string, periodicity, & outbound-upload bypass -> ``(probs, escalate, trigger)``."""
    model.eval()
    feats = extract_tier1_features(events, context, periodicity_peak)
    probs = torch.sigmoid(model(torch.from_numpy(feats))).cpu().numpy().astype(np.float32)
    outbound_nodns = detect_outbound_upload_nodns(events)
    escalate, trigger = tier1_should_escalate(
        probs,
        gamma_t1,
        periodicity_peak,
        window_strings,
        benign_string_cache=benign_string_cache,
        outbound_upload_nodns=outbound_nodns,
    )
    return probs, escalate, trigger


@torch.inference_mode()
def image_view(
    model: TrafficImageCNN,
    rasters: np.ndarray,
    series: np.ndarray,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Dual-Branch ``TrafficImageCNN`` -> ``(logits [N, C], z_img [N, 256])``."""
    model.eval()
    n = len(rasters)
    if n == 0:
        n_cls = int(model.arch["n_classes"])
        d = int(model.arch["d_model"])
        return np.zeros((0, n_cls), dtype=np.float32), np.zeros((0, d), dtype=np.float32)
    lg_parts, z_parts = [], []
    for i in range(0, n, batch_size):
        r = torch.from_numpy(np.ascontiguousarray(rasters[i : i + batch_size], dtype=np.float32))
        s = torch.from_numpy(np.ascontiguousarray(series[i : i + batch_size], dtype=np.float32))
        lg, z, _ = model.forward_with_embed(r, s)
        lg_parts.append(lg.cpu().numpy())
        z_parts.append(z.cpu().numpy())
    return np.concatenate(lg_parts, axis=0), np.concatenate(z_parts, axis=0)


@torch.inference_mode()
def fuse(
    model: DecoupledFusionModule,
    z_conn: np.ndarray,
    z_text_raw: np.ndarray,
    z_img: np.ndarray,
    present: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Stage-2 ``DecoupledFusionModule`` -> ``(logits_fused [N, C], z_fused [N, 256])``."""
    model.eval()
    lg, zf = model(
        torch.from_numpy(np.ascontiguousarray(z_conn, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(z_text_raw, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(z_img, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(present, dtype=bool)),
    )
    return lg.cpu().numpy(), zf.cpu().numpy()


def knn_ood(
    embeddings: np.ndarray,
    reference_native: np.ndarray,
    k: int = 20,
    reference_text_dropped: np.ndarray | None = None,
    *,
    z_img_query: np.ndarray | None = None,
    z_img_reference: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Deep kNN OOD distances (Stage-1 ``[z_conn || z_img]`` when ``z_img_*`` supplied, else ``embeddings``)."""
    if z_img_query is not None and z_img_reference is not None:
        q = stage1_concat_embeddings(embeddings, z_img_query)
        ref = stage1_concat_embeddings(reference_native, z_img_reference)
        bank = DeepKNN(k=k, metric="cosine", space="stage1_concat").fit(ref)
        return bank.score(q)
    bank = DeepKNN(k=k, metric="cosine", space="fused").fit(reference_native, reference_text_dropped)
    return bank.score(embeddings)
