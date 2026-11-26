"""Open-world, time-ordered splits with embargo, pure-normal host holdout, and 15-pair causal deduplication.

Each group is cut on its own time axis (whole slots only, so a window never straddles splits); the first
``embargo_slots`` slots after every cut are dropped. To evaluate genuinely unseen benign hosts without breaking
strict time monotonicity, ~25 ``pure_normal_hosts`` (normal hosts that never appear in any attack or ambiguous
window) have their train-time-block windows reassigned to ``excluded_host_train_period`` while retaining their
eval-time-block windows. All-pairs causal deduplication enforces zero hash collisions across all 15 window
split pairs on both ``content_hash`` and ``full_content_hash``.
"""

from itertools import combinations

import numpy as np
import polars as pl
from loguru import logger

from trilens.utils.config import DataConfig

SPLITS = ("train", "val", "report_test", "sealed_test")
EVAL_SPLITS = ("val", "report_test", "sealed_test")
DEDUP_ORDER = ("train", "hand_labelled", "train_unused", "val", "report_test", "sealed_test")


def _time_cut(
    g: pl.DataFrame, names: tuple[str, ...], fracs: tuple[float, ...], embargo: int
) -> pl.DataFrame:
    """Assign names to consecutive slot blocks holding ``fracs`` of the group's windows, then embargo cut edges."""
    per_slot = g.group_by("slot").len().sort("slot")
    total = per_slot["len"].sum()
    start = (per_slot["len"].cum_sum() - per_slot["len"]) / total
    edges = [sum(fracs[: i + 1]) for i in range(len(fracs) - 1)]
    idx = pl.Series([0] * per_slot.height)
    for e in edges:
        idx = idx + (start >= e).cast(pl.Int64)
    per_slot = per_slot.with_columns(split=pl.Series([names[i] for i in idx]))
    first = per_slot.group_by("split").agg(pl.col("slot").min().alias("first"))
    cut_starts = [r["first"] for r in first.iter_rows(named=True) if r["split"] != names[0]]
    embargoed = (
        pl.any_horizontal([(pl.col("slot") >= s) & (pl.col("slot") < s + embargo) for s in cut_starts])
        if cut_starts
        else pl.lit(False)
    )
    out = g.join(per_slot.select("slot", "split"), on="slot", how="left")
    return out.with_columns(split=pl.when(embargoed).then(pl.lit("embargo")).otherwise(pl.col("split")))


def select_heldout_normal_hosts(
    windows: pl.DataFrame,
    n_holdout: int,
    seed: int = 7,
) -> list[str]:
    """Select up to ``n_holdout`` pure-normal hosts stratified by event-volume decile.

    Pure-normal hosts are ``orig_h`` values that appear in ordinary benign ``train`` windows and NEVER
    appear in any attack or ambiguous window (excluding dual-role attacker hosts). When fewer than two
    eligible pure-normal hosts exist (e.g., minimal single-host unit-test fixtures), returns an empty list
    so training always retains benign traffic.

    Args:
        windows: Window table after ``_time_cut`` (must contain ``orig_h``, ``group``, ``category``, ``split``).
        n_holdout: Target count of pure-normal hosts to exclude from training.
        seed: Deterministic RNG seed for within-decile selection.

    Returns:
        Sorted list of selected pure-normal ``orig_h`` addresses.
    """
    if n_holdout <= 0 or "orig_h" not in windows.columns:
        return []
    attack_hosts = set(
        windows.filter(pl.col("category").is_in(["attack", "ambiguous"]))["orig_h"]
        .drop_nulls()
        .unique()
        .to_list()
    )
    normal_train = windows.filter((pl.col("group") == "normal") & (pl.col("split") == "train"))
    if normal_train.height == 0:
        return []
    vol_expr = (
        pl.col("n_events").sum().alias("volume")
        if "n_events" in normal_train.columns
        else pl.len().alias("volume")
    )
    eval_hosts = set(
        windows.filter((pl.col("group") == "normal") & pl.col("split").is_in(EVAL_SPLITS))["orig_h"]
        .drop_nulls()
        .unique()
        .to_list()
    )
    host_vols = (
        normal_train.filter(~pl.col("orig_h").is_in(list(attack_hosts)))
        .group_by("orig_h")
        .agg(vol_expr)
        .with_columns(in_eval=pl.col("orig_h").is_in(list(eval_hosts)))
        .sort(["volume", "orig_h"])
    )
    n_pure = host_vols.height
    if n_pure <= 1:
        return []
    target = min(n_holdout, n_pure - 1)
    if n_pure < 2 * n_holdout:
        target = min(target, max(1, n_pure // 3))

    # Prefer pure-normal hosts that bridge train and eval splits so held-out hosts are genuinely evaluated;
    # if more bridging hosts exist than target, stratify within bridging hosts by event-volume decile.
    bridging = host_vols.filter(pl.col("in_eval"))
    non_bridging = host_vols.filter(~pl.col("in_eval"))
    rng = np.random.default_rng(seed)

    def _stratified_pick(frame: pl.DataFrame, k: int) -> list[str]:
        n = frame.height
        if k <= 0 or n == 0:
            return []
        if k >= n:
            return frame["orig_h"].to_list()
        hosts = frame["orig_h"].to_list()
        n_bins = min(10, k, n)
        bins = np.array_split(np.arange(n), n_bins)
        base_take, rem = divmod(k, n_bins)
        counts = [base_take + (1 if i < rem else 0) for i in range(n_bins)]
        picked: list[int] = []
        leftovers: list[int] = []
        for b_idx, take in zip(bins, counts, strict=True):
            perm = rng.permutation(b_idx)
            actual = min(take, len(perm))
            picked.extend(int(i) for i in perm[:actual])
            leftovers.extend(int(i) for i in perm[actual:])
        if len(picked) < k and leftovers:
            extra = rng.permutation(leftovers)[: k - len(picked)]
            picked.extend(int(i) for i in extra)
        return [hosts[i] for i in picked]

    if bridging.height >= target:
        selected = _stratified_pick(bridging, target)
    else:
        selected = bridging["orig_h"].to_list() + _stratified_pick(non_bridging, target - bridging.height)
    return sorted(selected)


def assign_splits(windows: pl.DataFrame, cfg: DataConfig, seed: int = 7) -> pl.DataFrame:
    """Add ``split`` and ``group`` columns to labelled windows, including pure-normal host holdout.

    Groups: known attack families and ordinary benign traffic get train/val/report_test/sealed_test; the validation
    family goes wholly to val; held-out families and the held-out benign service go to report_test/sealed_test only.
    Ambiguous windows (0 < attack fraction < threshold) are excluded and counted. For up to
    ``cfg.pure_normal_holdout_hosts`` pure-normal hosts, their train-time-block windows are reassigned to
    ``excluded_host_train_period`` while their eval-time-block windows stay in evaluation, preserving strict time
    monotonicity and the 10-minute embargo.
    """
    f = cfg.split_fractions
    four = (SPLITS, (f["train"], f["val"], f["report_test"], f["sealed_test"]))
    two = (("report_test", "sealed_test"), (0.5, 0.5))
    w = windows.with_columns(
        group=pl.when(pl.col("category") == "ambiguous")
        .then(pl.lit("ambiguous"))
        .when((pl.col("category") == "normal") & (pl.col("dominant_service") == cfg.heldout_service))
        .then(pl.lit(f"normal:{cfg.heldout_service}"))
        .when(pl.col("category") == "normal")
        .then(pl.lit("normal"))
        .otherwise(pl.lit("attack:") + pl.col("family"))
    )
    parts = []
    for (group,), g in w.group_by("group", maintain_order=True):
        fam = str(group).removeprefix("attack:")
        if group == "ambiguous":
            parts.append(g.with_columns(split=pl.lit("excluded_ambiguous")))
        elif group == "normal" or fam in cfg.known_families:
            parts.append(_time_cut(g, *four, cfg.embargo_slots))
        elif fam == cfg.validation_family:
            parts.append(g.with_columns(split=pl.lit("val")))
        elif group == f"normal:{cfg.heldout_service}" or fam in cfg.heldout_families:
            parts.append(_time_cut(g, *two, cfg.embargo_slots))
        else:
            parts.append(g.with_columns(split=pl.lit("excluded_family")))
    out = pl.concat(parts).sort("window_id")

    heldout = select_heldout_normal_hosts(out, cfg.pure_normal_holdout_hosts, seed=seed)
    if heldout:
        mask = (pl.col("split") == "train") & (pl.col("group") == "normal") & pl.col("orig_h").is_in(heldout)
        n_moved = int(out.select(mask.sum()).item())
        out = out.with_columns(
            split=pl.when(mask).then(pl.lit("excluded_host_train_period")).otherwise(pl.col("split"))
        )
        logger.bind(heldout_normal_hosts=len(heldout), windows_moved=n_moved).info(
            "pure-normal hosts held out from train time block"
        )
    return out


def heldout_normal_hosts(windows: pl.DataFrame) -> list[str]:
    """Return the sorted list of pure-normal hosts excluded from train time blocks."""
    if "orig_h" not in windows.columns or "split" not in windows.columns:
        return []
    return sorted(
        windows.filter(pl.col("split") == "excluded_host_train_period")["orig_h"]
        .drop_nulls()
        .unique()
        .to_list()
    )


def enforce_pairwise_dedup(
    windows: pl.DataFrame,
    order: tuple[str, ...] = DEDUP_ORDER,
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Enforce zero hash collisions across all split pairs in strict causal precedence order.

    For each split ``s`` in ``order`` (default: ``train, hand_labelled, train_unused, val, report_test,
    sealed_test``), any row whose ``content_hash`` or ``full_content_hash`` (when present) occurred in any
    earlier split ``e`` is reassigned to ``f"dup_of_{e}"``. Intra-split duplicates remain within ``s`` and
    are reported via ``unique_content_hash_rate``.

    Args:
        windows: Window table with ``split`` and ``content_hash`` (and optional ``full_content_hash``).
        order: Causal precedence tuple of split names.

    Returns:
        ``(deduped_windows, report)`` where ``report`` contains ``total_moved``, ``moved_by_target``,
        ``cross_split_dup_matrix`` (6x6 earlier->later collision counts before removal), and
        ``unique_content_hash_rate`` per split.
    """
    has_full = "full_content_hash" in windows.columns
    splits_arr = windows["split"].to_list()
    ch_arr = windows["content_hash"].to_list()
    fh_arr = windows["full_content_hash"].to_list() if has_full else [None] * len(splits_arr)

    seen_ch: dict[str, str] = {}
    seen_fh: dict[str, str] = {}
    matrix: dict[str, dict[str, int]] = {a: {b: 0 for b in order} for a in order}
    moved_by_target: dict[str, int] = {}
    new_splits = list(splits_arr)
    total_moved = 0

    for cur in order:
        cur_indices = [i for i, s in enumerate(new_splits) if s == cur]
        kept_ch: list[str] = []
        kept_fh: list[str] = []
        for idx in cur_indices:
            ch = ch_arr[idx]
            fh = fh_arr[idx]
            earlier: str | None = None
            if ch is not None and ch in seen_ch:
                earlier = seen_ch[ch]
            elif has_full and fh is not None and fh in seen_fh:
                earlier = seen_fh[fh]
            if earlier is not None:
                target = f"dup_of_{earlier}"
                new_splits[idx] = target
                matrix[earlier][cur] += 1
                moved_by_target[target] = moved_by_target.get(target, 0) + 1
                total_moved += 1
            else:
                if ch is not None:
                    kept_ch.append(ch)
                if has_full and fh is not None:
                    kept_fh.append(fh)
        for ch in kept_ch:
            seen_ch.setdefault(ch, cur)
        for fh in kept_fh:
            seen_fh.setdefault(fh, cur)

    out = windows.with_columns(split=pl.Series("split", new_splits, dtype=pl.String))

    unique_rate: dict[str, dict[str, float | int]] = {}
    for s in order:
        sub = out.filter(pl.col("split") == s)
        n = sub.height
        u_ch = sub["content_hash"].n_unique() if n else 0
        entry: dict[str, float | int] = {
            "windows": n,
            "unique_content_hash": u_ch,
            "unique_content_hash_rate": round(u_ch / n, 6) if n else 1.0,
        }
        if has_full:
            u_fh = sub["full_content_hash"].n_unique() if n else 0
            entry["unique_full_content_hash"] = u_fh
            entry["unique_full_content_hash_rate"] = round(u_fh / n, 6) if n else 1.0
        unique_rate[s] = entry

    if total_moved:
        logger.bind(total_moved=total_moved, moved_by_target=moved_by_target).info(
            "all-pairs cross-split duplicates reassigned"
        )

    report: dict[str, object] = {
        "order": list(order),
        "total_moved": total_moved,
        "moved_by_target": moved_by_target,
        "cross_split_dup_matrix": matrix,
        "unique_content_hash_rate": unique_rate,
    }
    return out, report


def verify_zero_cross_split_collisions(
    windows: pl.DataFrame,
    order: tuple[str, ...] = DEDUP_ORDER,
) -> dict[str, int]:
    """Return any non-zero pair collision counts across all C(len(order), 2) pairs on both hash columns."""
    cols = ["content_hash"] + (["full_content_hash"] if "full_content_hash" in windows.columns else [])
    by_split: dict[str, dict[str, set[str]]] = {}
    for s in order:
        sub = windows.filter(pl.col("split") == s)
        by_split[s] = {c: set(sub[c].drop_nulls().to_list()) for c in cols}
    collisions: dict[str, int] = {}
    for a, b in combinations(order, 2):
        for c in cols:
            n = len(by_split[a][c] & by_split[b][c])
            if n:
                collisions[f"{a}∩{b}:{c}"] = n
    return collisions


def drop_cross_split_duplicates(windows: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Backward-compatible wrapper around :func:`enforce_pairwise_dedup` returning ``(df, total_moved)``."""
    out, report = enforce_pairwise_dedup(windows)
    return out, int(report["total_moved"])


def host_family_matrix(windows: pl.DataFrame) -> pl.DataFrame:
    """Emit ``orig_h x family x split`` window counts (``outputs/data/host_family_matrix.csv``)."""
    return (
        windows.with_columns(family=pl.col("family").fill_null("normal"))
        .group_by("orig_h", "family", "split")
        .len()
        .rename({"len": "windows"})
        .sort(["orig_h", "family", "split"])
    )


def split_table(windows: pl.DataFrame) -> pl.DataFrame:
    """Window counts per group x split (the report's split-size table), columns in pipeline order."""
    t = (
        windows.group_by("group", "split")
        .len()
        .pivot(on="split", index="group", values="len")
        .fill_null(0)
        .sort("group")
    )
    order = [
        "train",
        "hand_labelled",
        "train_unused",
        "val",
        "report_test",
        "sealed_test",
        "embargo",
        "excluded_host_train_period",
        "dup_of_train",
        "dup_of_hand_labelled",
        "dup_of_train_unused",
        "dup_of_val",
        "dup_of_report_test",
        "excluded_ambiguous",
        "excluded_family",
    ]
    return t.select(
        "group", *[c for c in order if c in t.columns], *sorted(set(t.columns) - {"group", *order})
    )
