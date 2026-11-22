"""Seeding and determinism for Python, NumPy and PyTorch."""

import random

import numpy as np
import torch
from loguru import logger


def make_repeatable(seed: int, threads: int) -> None:
    """Seed every RNG and pin CPU threading so reruns on one machine are identical.

    Same machine, same thread count: bit-identical losses. Across CPUs/OSes, BLAS kernels differ, so metrics agree
    within the tolerance stated in docs/decisions.md (D-REPRO).

    Args:
        seed: Seed for ``random``, NumPy and torch.
        threads: Intra-op CPU threads for torch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    logger.bind(seed=seed, threads=threads).info("seeded python/numpy/torch")
