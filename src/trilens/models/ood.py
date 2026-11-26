"""Open-world OOD detectors: Dual-Mode Deep kNN bank + Energy, MSP, and Mahalanobis comparators (Spec §5.4, §7.1).

The Dual-Mode Deep kNN reference bank stores L2-normalized training embeddings populated with BOTH:
1. Native ``train`` fused embeddings (exact observed modality mask ``m``), AND
2. Text-dropped (``m=[1, 0, 1]``) fused embeddings for every string-bearing ``train`` window.
This prevents false OOD distance spikes on conn-only ``UWF-ZeekData24`` and under TLS 1.3 / DNS blackout (R2).
"""

import json
from pathlib import Path
from typing import Literal

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization (float32)."""
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norm, eps)).astype(np.float32)


def stage1_concat_embeddings(z_conn: np.ndarray, z_img: np.ndarray) -> np.ndarray:
    """Equal-weighted L2-normalized Stage-1 concatenation ``[l2(z_conn) || l2(z_img)]`` (512-d, blackout-immune)."""
    zc = l2_normalize(z_conn)
    zi = l2_normalize(z_img)
    return l2_normalize(np.concatenate([zc, zi], axis=1))


class DeepKNN:
    """Non-parametric Deep kNN OOD scorer supporting Stage-1 ``[z_conn || z_img]`` and Dual-Mode ``z_fused`` banks."""

    def __init__(
        self,
        k: int = 10,
        metric: Literal["cosine", "euclidean"] = "cosine",
        agg: Literal["kth", "mean"] = "kth",
        space: Literal["stage1_concat", "fused"] = "fused",
    ) -> None:
        """Configure kNN distance metric, embedding space, and neighborhood size."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = int(k)
        self.metric: Literal["cosine", "euclidean"] = metric
        self.agg: Literal["kth", "mean"] = agg
        self.space: Literal["stage1_concat", "fused"] = space
        self.bank: np.ndarray | None = None
        self.n_native: int = 0
        self.n_text_dropped: int = 0

    def fit(
        self, native_embeddings: np.ndarray, text_dropped_embeddings: np.ndarray | None = None
    ) -> DeepKNN:
        """Populate the Dual-Mode reference bank with native and optional text-dropped training embeddings.

        Args:
            native_embeddings: ``[N_native, D]`` training embeddings under observed modality masks.
            text_dropped_embeddings: Optional ``[N_drop, D]`` training embeddings recomputed with ``m=[1, 0, 1]``.

        Returns:
            ``self`` for chaining.
        """
        nat = l2_normalize(native_embeddings)
        self.n_native = len(nat)
        if text_dropped_embeddings is not None and len(text_dropped_embeddings) > 0:
            drp = l2_normalize(text_dropped_embeddings)
            self.n_text_dropped = len(drp)
            self.bank = np.ascontiguousarray(np.concatenate([nat, drp], axis=0), dtype=np.float32)
        else:
            self.n_text_dropped = 0
            self.bank = np.ascontiguousarray(nat, dtype=np.float32)
        return self

    def score(
        self,
        query_embeddings: np.ndarray,
        batch_size: int = 512,
        *,
        n_events: np.ndarray | None = None,
        min_image_events: int = 3,
    ) -> np.ndarray:
        """Compute OOD distance per query row (higher = more out-of-distribution, >= 0.0).

        When ``self.space == "stage1_concat"`` and ``n_events`` is provided, sparse windows with fewer than
        ``min_image_events`` (default 3) events lack a non-trivial 2D traffic image or inter-arrival distribution;
        those rows use exact zero-evidence image imputation (``cos_img := 1.0``, reducing cosine distance to
        ``0.5 * d_conn`` on the first half of the bank) to prevent spurious 1–2 packet cross-view OOD spikes.
        """
        if self.bank is None or len(self.bank) == 0:
            raise RuntimeError("DeepKNN bank is empty; call fit() or load() first")
        q = l2_normalize(query_embeddings)
        n = len(q)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        k_eff = min(self.k, len(self.bank))
        out = np.empty(n, dtype=np.float32)
        bank_t = self.bank.T  # [D, M]
        for i in range(0, n, batch_size):
            qb = q[i : i + batch_size]
            sim = np.clip(qb @ bank_t, -1.0, 1.0)
            if self.metric == "cosine":
                dist = np.maximum(0.0, 1.0 - sim)
            else:
                # For L2-normalized vectors: ||u - v||_2 = sqrt(max(0, 2 - 2 * u.v)).
                dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sim))
            part = np.partition(dist, k_eff - 1, axis=1)[:, :k_eff]
            out[i : i + batch_size] = part.max(axis=1) if self.agg == "kth" else part.mean(axis=1)

        if (
            self.space == "stage1_concat"
            and self.metric == "cosine"
            and n_events is not None
            and self.bank.shape[1] >= 2
            and self.bank.shape[1] % 2 == 0
        ):
            ev_arr = np.asarray(n_events, dtype=np.int64)
            sparse = np.flatnonzero(ev_arr < int(min_image_events))
            if len(sparse) > 0:
                half = self.bank.shape[1] // 2
                bc_t = l2_normalize(self.bank[:, :half]).T
                qc_all = l2_normalize(np.asarray(query_embeddings, dtype=np.float32)[sparse, :half])
                for i in range(0, len(sparse), batch_size):
                    sub_idx = sparse[i : i + batch_size]
                    sim_c = np.clip(qc_all[i : i + batch_size] @ bc_t, -1.0, 1.0)
                    dist_c = np.maximum(0.0, 1.0 - sim_c)
                    part_c = np.partition(dist_c, k_eff - 1, axis=1)[:, :k_eff]
                    dc = part_c.max(axis=1) if self.agg == "kth" else part_c.mean(axis=1)
                    out[sub_idx] = (0.5 * dc).astype(np.float32)
        return out

    def save(self, path: Path) -> None:
        """Persist bank array and metadata to ``.npz`` + ``.json``."""
        if self.bank is None:
            raise RuntimeError("cannot save an unfitted DeepKNN bank")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, bank=self.bank)
        meta = {
            "k": self.k,
            "metric": self.metric,
            "agg": self.agg,
            "space": self.space,
            "n_native": self.n_native,
            "n_text_dropped": self.n_text_dropped,
            "dim": int(self.bank.shape[1]),
        }
        path.with_suffix(".json").write_text(
            json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n"
        )

    @classmethod
    def load(cls, path: Path) -> DeepKNN:
        """Restore a persisted ``DeepKNN`` bank."""
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        obj = cls(
            k=int(meta["k"]),
            metric=meta["metric"],
            agg=meta.get("agg", "kth"),
            space=meta.get("space", "fused"),
        )
        with np.load(path, allow_pickle=False) as z:
            obj.bank = np.ascontiguousarray(z["bank"], dtype=np.float32)
        obj.n_native = int(meta.get("n_native", len(obj.bank)))
        obj.n_text_dropped = int(meta.get("n_text_dropped", 0))
        return obj


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Free-energy OOD score ``-T * logsumexp(logits / T)`` (higher = more out-of-distribution)."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    m = z.max(axis=-1, keepdims=True)
    lse = m.squeeze(-1) + np.log(np.exp(z - m).sum(axis=-1))
    return (-float(temperature) * lse).astype(np.float32)


def msp_ood_score(probs: np.ndarray) -> np.ndarray:
    """Maximum-softmax-probability OOD score ``1 - max_k p_k`` (higher = more OOD)."""
    return (1.0 - np.asarray(probs, dtype=np.float32).max(axis=-1)).astype(np.float32)


msp_score = msp_ood_score


class MahalanobisOOD:
    """Class-conditional tied-covariance Mahalanobis distance OOD scorer (Ablation A6 comparator)."""

    def __init__(self, reg: float = 1e-3) -> None:
        """Initialize with diagonal covariance shrinkage ``reg``."""
        self.reg = float(reg)
        self.means: np.ndarray | None = None
        self.precision: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray, y: np.ndarray) -> MahalanobisOOD:
        """Fit class means and tied regularized inverse covariance on known-class training embeddings."""
        z = np.asarray(embeddings, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        classes = np.unique(y_arr[y_arr >= 0])
        means = []
        centered = []
        for c in classes:
            zc = z[y_arr == c]
            mu = zc.mean(axis=0)
            means.append(mu)
            centered.append(zc - mu)
        diff = np.concatenate(centered, axis=0)
        cov = (diff.T @ diff) / max(len(diff), 1)
        cov += self.reg * np.eye(cov.shape[0], dtype=np.float64)
        self.means = np.stack(means, axis=0)
        self.precision = np.linalg.pinv(cov)
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """Minimum Mahalanobis distance to any known class mean (higher = more OOD)."""
        if self.means is None or self.precision is None:
            raise RuntimeError("MahalanobisOOD is not fitted")
        z = np.asarray(embeddings, dtype=np.float64)
        dists = []
        for mu in self.means:
            d = z - mu
            md2 = np.sum((d @ self.precision) * d, axis=-1)
            dists.append(np.sqrt(np.maximum(md2, 0.0)))
        return np.min(np.stack(dists, axis=1), axis=1).astype(np.float32)
