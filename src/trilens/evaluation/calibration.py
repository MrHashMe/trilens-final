"""Calibration: temperature scaling fitted on validation, ECE with per-bin counts, reliability diagrams."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be chosen first)
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature minimising validation NLL (LBFGS on log T, so T stays positive)."""
    lt = torch.zeros(1, requires_grad=True)
    x, t = torch.from_numpy(logits).double(), torch.from_numpy(y).long()
    opt = torch.optim.LBFGS([lt], lr=0.1, max_iter=200)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x / lt.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(lt.exp().item())


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Row-wise softmax of logits / T."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece_table(conf: np.ndarray, correct: np.ndarray, bins: int, scheme: str = "width") -> tuple[float, pl.DataFrame]:
    """Expected calibration error of top-label confidence, with the per-bin table it is computed from.

    Args:
        conf: Top-label confidence per item.
        correct: Whether the top label was right.
        bins: Number of bins.
        scheme: ``width`` (equal-width bins on [0,1]) or ``mass`` (equal-count bins).
    """
    if scheme == "width":
        edges = np.linspace(0.0, 1.0, bins + 1)
    else:
        edges = np.unique(np.quantile(conf, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, len(edges) - 2)
    rows, ece = [], 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        c = float(conf[m].mean()) if n else float("nan")
        a = float(correct[m].mean()) if n else float("nan")
        if n:
            ece += n / len(conf) * abs(a - c)
        rows.append((b, float(edges[b]), float(edges[b + 1]), n, c, a))
    table = pl.DataFrame(rows, schema={"bin": pl.Int32, "lo": pl.Float64, "hi": pl.Float64, "count": pl.Int64,
                                       "confidence": pl.Float64, "accuracy": pl.Float64}, orient="row")
    return float(ece), table


def reliability_diagram(tables: dict[str, pl.DataFrame], path: Path, title: str) -> None:
    """Accuracy vs confidence per bin for each labelled table, bar width = bin, with per-bin counts annotated."""
    fig, axes = plt.subplots(1, len(tables), figsize=(4.0 * len(tables), 2.6), squeeze=False)
    for ax, (name, t) in zip(axes[0], tables.items(), strict=True):
        t = t.filter(pl.col("count") > 0)
        ax.bar(t["lo"], t["accuracy"], width=t["hi"] - t["lo"], align="edge", alpha=0.75, edgecolor="black",
               label="accuracy")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        # Gap bars (Guo et al. 2017): red above a bar = over-confident in that bin, red inside it = under-confident.
        ax.bar(t["lo"], t["confidence"] - t["accuracy"], bottom=t["accuracy"], width=t["hi"] - t["lo"], align="edge",
               color="tab:red", alpha=0.35, edgecolor="tab:red", hatch="//", label="gap to bin mean confidence")
        for lo, hi, acc, n in t.select("lo", "hi", "accuracy", "count").iter_rows():
            ax.text((lo + hi) / 2, min(acc + 0.03, 1.02), str(n), ha="center", fontsize=5.5)
        ax.set(xlim=(0, 1), ylim=(0, 1.08), xlabel="confidence (top label)", ylabel="accuracy", title=name)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))  # room for the shared legend
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
