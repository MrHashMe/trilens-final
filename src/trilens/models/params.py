"""Parameter table computed from instantiated modules, checked against the course limits.

Limits: each model <= 200M parameters; pretrained + fine-tuned total <= 1B; each from-scratch model <= 50M.
"""

import polars as pl
from torch import nn

from trilens.data.windows import CONTEXT, event_feature_names
from trilens.models.conn import ConnTransformer
from trilens.models.stubs import PUBLISHED_SIZES, EdgeGNN, FusionHead, Tier1MLP
from trilens.utils.config import Config

LIMIT_MODEL = 200_000_000
LIMIT_PRETRAINED_TOTAL = 1_000_000_000
LIMIT_SCRATCH = 50_000_000


def count(m: nn.Module, trainable_only: bool = False) -> int:
    """Number of parameters (buffers excluded)."""
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)


def parameter_table(cfg: Config, include_pretrained: bool = True) -> pl.DataFrame:
    """One row per component: kind, status at this milestone, total and trainable parameters, source of the count."""
    n_cls = 1 + len(cfg.data.known_families)
    conn = ConnTransformer.from_config(cfg.scratch, len(event_feature_names()), len(CONTEXT), n_cls,
                                       cfg.data.max_events)
    rows = [
        ("Conn-sequence Transformer", "scratch", "trained", count(conn), count(conn, True), "computed"),
        ("Tier-1 MLP", "scratch", "stub (final stage)", count(Tier1MLP()), count(Tier1MLP()), "computed"),
        ("Edge-GNN", "scratch", "stub (final stage)", count(EdgeGNN()), count(EdgeGNN()), "computed"),
        ("Fusion + per-view heads", "scratch", "stub (final stage)", count(FusionHead(n_classes=n_cls)),
         count(FusionHead(n_classes=n_cls)), "computed"),
    ]
    if include_pretrained:
        from trilens.models.text import build_lora  # heavy import only when the pretrained row is wanted

        lora = build_lora(cfg.finetune)
        rows.append(("ModernBERT-base + LoRA (r=16, Wqkv) + head", "pretrained+fine-tuned", "trained",
                     count(lora), count(lora, True), "computed"))
    rows += [(name, "pretrained (frozen)", "not instantiated", n, 0, "published") for name, n in PUBLISHED_SIZES.items()]
    return pl.DataFrame(rows, schema={"component": pl.String, "kind": pl.String, "status": pl.String,
                                      "params": pl.Int64, "trainable": pl.Int64, "count_source": pl.String},
                        orient="row")


def check_limits(table: pl.DataFrame) -> list[str]:
    """Violations of the course limits (empty list = compliant)."""
    problems = [f"{r['component']}: {r['params']:,} > 200M" for r in table.iter_rows(named=True)
                if r["params"] > LIMIT_MODEL]
    problems += [f"{r['component']}: scratch {r['params']:,} > 50M" for r in table.iter_rows(named=True)
                 if r["kind"] == "scratch" and r["params"] > LIMIT_SCRATCH]
    pre = table.filter(pl.col("kind") != "scratch")["params"].sum()
    if pre > LIMIT_PRETRAINED_TOTAL:
        problems.append(f"pretrained + fine-tuned total {pre:,} > 1B")
    return problems
