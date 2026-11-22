"""Cluster bootstrap confidence intervals (clusters = host x hour) and paired differences between systems.

Windows from one host in one hour are strongly correlated (one attack run, one benign session), so resampling
windows independently would understate uncertainty; whole clusters are resampled instead.
"""

from collections.abc import Callable

import numpy as np


def cluster_index(clusters: np.ndarray) -> list[np.ndarray]:
    """Item indices per distinct cluster label."""
    _, inv = np.unique(clusters, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.cumsum(np.bincount(inv))
    return np.split(order, bounds[:-1])


def cluster_bootstrap(metric: Callable[[np.ndarray], float], clusters: np.ndarray, n: int, seed: int,
                      level: float) -> tuple[float, float, float]:
    """Point estimate and percentile interval of ``metric(indices)`` under cluster resampling.

    Resamples where the metric is undefined (NaN, e.g. no positives drawn) are skipped and do not count.
    """
    groups = cluster_index(clusters)
    rng = np.random.default_rng(seed)
    point = metric(np.arange(len(clusters)))
    stats = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        v = metric(np.concatenate([groups[i] for i in pick]))
        if np.isfinite(v):
            stats.append(v)
    if not stats:
        return point, float("nan"), float("nan")
    a = (1 - level) / 2
    return point, float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


def paired_difference(metric_a: Callable[[np.ndarray], float], metric_b: Callable[[np.ndarray], float],
                      clusters: np.ndarray, n: int, seed: int, level: float) -> tuple[float, float, float]:
    """Interval for metric_a - metric_b, both evaluated on the same resampled clusters."""
    return cluster_bootstrap(lambda idx: metric_a(idx) - metric_b(idx), clusters, n, seed, level)
