"""`trilens evaluate`: every reported number, computed on the held-out report_test split only.

Thresholds and the temperature come from configs/thresholds.json (validation). The sealed final-test split is
never read here. Every output is stamped with git sha and config hash.
"""

import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from loguru import logger  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows  # noqa: E402
from trilens.evaluation import baselines as bl  # noqa: E402
from trilens.evaluation.bootstrap import cluster_bootstrap, paired_difference  # noqa: E402
from trilens.evaluation.calibration import ece_table, reliability_diagram, softmax  # noqa: E402
from trilens.evaluation.results import EvaluationResult, Interval  # noqa: E402
from trilens.pipeline.triage import (  # noqa: E402
    NO_FAMILY,
    OFF,
    Scorer,
    Thresholds,
    _largest_threshold,
    decide,
    load_thresholds,
    operating_point,
    window_costs,
)
from trilens.utils.config import Config  # noqa: E402
from trilens.utils.provenance import ReleaseManifest, stamp, write_json  # noqa: E402
from trilens.utils.resources import peak_rss_mb  # noqa: E402

# ---------------------------------------------------------------- metric functions over an index subset


def _macro_f1(y: np.ndarray, pred: np.ndarray, n_cls: int):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        k = idx[y[idx] != UNKNOWN]
        return float(f1_score(y[k], pred[k], average="macro", labels=list(range(n_cls)), zero_division=0)) if len(k) else np.nan
    return f


def _rate(mask: np.ndarray, hit: np.ndarray):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        m = mask[idx]
        return float(hit[idx][m].mean()) if m.any() else np.nan
    return f


def _auroc(pos: np.ndarray, neg: np.ndarray, score: np.ndarray):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        p, n = pos[idx], neg[idx]
        if not p.any() or not n.any():
            return np.nan
        sel = p | n
        return float(roc_auc_score(p[sel], score[idx][sel]))
    return f


def _cost(per: np.ndarray):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        return float(per[idx].mean() * 1000)
    return f


# ---------------------------------------------------------------- systems


def _system_metrics(cfg: Config, name: str, te: WindowSet, probs: np.ndarray, decision: tuple[np.ndarray, ...],
                    ood_score: np.ndarray | None, clusters: np.ndarray) -> dict[str, object]:
    """All window-level metrics of one system with cluster-bootstrap intervals."""
    ev = cfg.evaluation
    n_cls = probs.shape[1]
    y = te.y
    verdict, family = decision[0], decision[-1]
    group = te.meta["group"].to_numpy()
    benign = y == 0
    unknown = y == UNKNOWN
    known_attack = y > 0
    heldout_service = group == f"normal:{cfg.data.heldout_service}"
    pred = probs.argmax(1)
    escalated = verdict != "normal"
    in_dist = ~unknown

    def ci(fn) -> dict[str, float]:  # noqa: ANN001
        p, lo, hi = cluster_bootstrap(fn, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)
        return {"value": p, "ci_low": lo, "ci_high": hi}

    out: dict[str, object] = {
        "system": name,
        "known_macro_f1": ci(_macro_f1(y, pred, n_cls)),
        "unknown_to_normal_leakage": ci(_rate(unknown, verdict == "normal")),
        "benign_false_escalation": ci(_rate(benign, escalated)),
        "heldout_service_false_escalation": ci(_rate(heldout_service, escalated)),
        "known_attack_missed": ci(_rate(known_attack, verdict == "normal")),
        "unknown_named_as_known_family": ci(_rate(unknown, verdict == "malicious")),
        "known_attack_named_correctly": ci(_rate(known_attack, family == y)),
        "cost_per_1000": ci(_cost(window_costs(ev.costs, y, verdict, family))),
        "escalations_per_1000": ci(lambda idx: float(escalated[idx].mean() * 1000)),
    }
    if ood_score is not None:
        out["ood_auroc_heldout"] = ci(_auroc(unknown, in_dist, ood_score))
    out["verdicts"] = {v: int((verdict == v).sum()) for v in ("normal", "malicious", "anomalous")}
    return out


def _no_views(n: int) -> tuple[np.ndarray, list[list[str]]]:
    return np.full(n, np.nan), [[] for _ in range(n)]


def _open_world(cfg: Config, p_va: np.ndarray, y_va: np.ndarray, p_te: np.ndarray) -> tuple[np.ndarray, ...]:
    """Single-view system: its own (theta, tau_m) chosen on validation by the same code as TriLens, full budget."""
    s_va, r_va = _no_views(len(p_va))
    theta, tau_m, _ = operating_point(p_va, y_va, s_va, r_va, cfg.pipeline.benign_false_escalation_budget, 0.0,
                                      cfg.evaluation)
    return decide(p_te, *_no_views(len(p_te)), theta, tau_m, OFF)


def _max_prob_rule(cfg: Config, p_va: np.ndarray, y_va: np.ndarray, p_te: np.ndarray) -> tuple[np.ndarray, ...]:
    """The proposal's original baseline rule: argmax class, abstain (anomalous) when max probability < tau.

    tau is the largest value whose validation benign escalation stays within budget; when argmax errors alone exceed
    the budget no tau can meet it and the row is reported at its actual (higher) escalation rate.
    """
    benign = y_va == 0
    base = benign & (p_va.argmax(1) != 0)
    allowed = int(np.floor(cfg.pipeline.benign_false_escalation_budget * benign.sum())) - int(base.sum())
    tau = _largest_threshold(p_va.max(1)[benign & ~base], allowed)
    top = p_te.argmax(1)
    verdict = np.where(top == 0, "normal", "malicious").astype(object)
    low = p_te.max(1) < tau
    verdict[low] = "anomalous"
    family = np.where(verdict == "malicious", top, NO_FAMILY)
    return verdict, family


def _energy(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / temperature
    m = z.max(1, keepdims=True)
    return -(m.squeeze(1) + np.log(np.exp(z - m).sum(1)))  # higher = more out-of-distribution


# ---------------------------------------------------------------- figures


def _released_epoch(cfg: Config, name: str, df: pl.DataFrame) -> float | None:
    """CSV epoch of the released checkpoint: its manifest name carries the step (text) or the epoch (conn)."""
    path = cfg.paths.checkpoints / "release" / "manifest.json"
    entry = getattr(ReleaseManifest.model_validate_json(path.read_text(encoding="utf-8")), name) \
        if path.exists() else None
    if entry is None:
        return None
    col = "step" if "-step" in entry.selected_from else "epoch"
    m = re.search(rf"{col}(\d+)", entry.selected_from)
    hit = df.filter(pl.col(col) == int(m[1]))["epoch"] if m else []
    return float(hit[0]) if len(hit) else None


def learning_curves(cfg: Config) -> None:
    """Train/validation curves from the per-epoch CSVs, release dashed (outputs/figures/learning_curves.png)."""
    runs = [(n, cfg.paths.outputs / "training" / f"{n}_epochs.csv") for n in ("conn", "text")]
    runs = [(n, pl.read_csv(p)) for n, p in runs if p.exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2 * len(runs), figsize=(3 * 2 * len(runs), 2.1))
    for i, (name, df) in enumerate(runs):
        rel = _released_epoch(cfg, name, df)
        ax = axes[2 * i]
        ax.plot(df["epoch"], df["train_loss"], "o-", label="train loss")
        ax.plot(df["epoch"], df["val_loss"], "s-", label="validation loss")
        ax.set(xlabel="epoch", ylabel="loss", title=f"{name}: loss")
        if rel is not None:
            ax.axvline(rel, color="0.4", ls="--", lw=1, label="released")
        ax.legend(fontsize=8)
        ax = axes[2 * i + 1]
        for m in [c for c in df.columns if c.startswith("val_") and c != "val_loss"]:
            ax.plot(df["epoch"], df[m], "o-", label=m)
        ax.set(xlabel="epoch", ylabel="metric", title=f"{name}: validation metrics", ylim=(0, 1.02))
        if rel is not None:
            ax.axvline(rel, color="0.4", ls="--", lw=1)  # labelled in the loss panel; keeps this legend clear
        ax.legend(fontsize=7)
    fig.tight_layout()
    path = cfg.paths.outputs / "figures" / "learning_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main


def evaluate(cfg: Config) -> EvaluationResult:
    """Run the full evaluation and write outputs/eval/*, outputs/figures/*."""
    t0 = time.time()
    ev, out = cfg.evaluation, cfg.paths.outputs / "eval"
    out.mkdir(parents=True, exist_ok=True)
    names = classes(cfg)
    th: Thresholds = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    tr = load_windows(cfg, ("train",), purpose="baseline-fit")
    va = load_windows(cfg, ("val",), purpose="baseline-thresholds")
    te = load_windows(cfg, ("report_test",), purpose="intermediate-report evaluation")
    hour = (te.meta["slot"] * cfg.data.window_seconds // 3600).cast(pl.String)
    clusters = (te.meta["orig_h"] + "|" + hour).to_numpy()

    # TriLens: conn + strings + rules (and conn-only ablation)
    logits = scorer.conn_logits(te)
    probs = softmax(logits, th.temperature)
    s_te = scorer.string_scores([list(x or []) for x in te.meta["strings"].to_list()])
    rules = scorer.rule_hits(te)
    verdict, reason, family = decide(probs, s_te, rules, th.theta, th.tau_m, th.tau_s)
    systems = [_system_metrics(cfg, "TriLens (conn + strings + Tier 0)", te, probs, (verdict, family),
                               _energy(logits, th.temperature), clusters)]
    probs_va = softmax(scorer.conn_logits(va), th.temperature)
    systems.append(_system_metrics(cfg, "Conn Transformer only", te, probs, _open_world(cfg, probs_va, va.y, probs),
                                   _energy(logits, th.temperature), clusters))

    # Baselines and controls (refit here on the ledger's training windows; thresholds on validation)
    x_tr, x_va, x_te = (bl.window_aggregates(w) for w in (tr, va, te))
    hgb = bl.fit_hgb(x_tr, tr.y, cfg.seed)
    p_va, p_te = bl.proba_full(hgb, x_va, len(names)), bl.proba_full(hgb, x_te, len(names))
    d_hgb = _open_world(cfg, p_va, va.y, p_te)
    v_hgb = d_hgb[0]
    systems.append(_system_metrics(cfg, "HGB on window aggregates (LightGBM-class baseline)", te, p_te, d_hgb,
                                   1 - p_te.max(1), clusters))
    systems.append(_system_metrics(cfg, "HGB + max-probability threshold (proposal's original rule)", te, p_te,
                                   _max_prob_rule(cfg, p_va, va.y, p_te), 1 - p_te.max(1), clusters))
    log_n_va, log_n_te = va.context[:, 0], te.context[:, 0]
    t_count = bl.count_rule_threshold(log_n_va[va.y == 0], cfg.pipeline.benign_false_escalation_budget)
    v_count = np.where(log_n_te >= t_count, "anomalous", "normal").astype(object)
    p_count = np.zeros((len(te), len(names)))
    p_count[:, 0] = 1.0
    systems.append(_system_metrics(cfg, "Event-count rule (control)", te, p_count,
                                   (v_count, np.full(len(te), NO_FAMILY)), log_n_te, clusters))
    for label, feats in (("Identifier-only HGB (control)", bl.identifier_features),
                         ("View-presence-only HGB (control)", bl.presence_features)):
        f_tr, f_va, f_te = (feats(w) for w in (tr, va, te))
        hgb_c = bl.fit_hgb(f_tr, tr.y, cfg.seed)
        p_c_te = bl.proba_full(hgb_c, f_te, len(names))
        d_c = _open_world(cfg, bl.proba_full(hgb_c, f_va, len(names)), va.y, p_c_te)
        systems.append(_system_metrics(cfg, label, te, p_c_te, d_c, 1 - p_c_te.max(1), clusters))
    hgb_sh = bl.fit_hgb(x_tr, tr.y, cfg.seed, shuffle=True)
    p_sh_te = bl.proba_full(hgb_sh, x_te, len(names))
    d_sh = _open_world(cfg, bl.proba_full(hgb_sh, x_va, len(names)), va.y, p_sh_te)
    systems.append(_system_metrics(cfg, "Shuffled-label HGB (control)", te, p_sh_te, d_sh, 1 - p_sh_te.max(1),
                                   clusters))

    # Paired differences TriLens vs HGB (same resampled clusters)
    n_cls = len(names)
    pairs = {
        "known_macro_f1_trilens_minus_hgb": (_macro_f1(te.y, probs.argmax(1), n_cls),
                                             _macro_f1(te.y, p_te.argmax(1), n_cls)),
        "leakage_trilens_minus_hgb": (_rate(te.y == UNKNOWN, verdict == "normal"),
                                      _rate(te.y == UNKNOWN, v_hgb == "normal")),
        "benign_escalation_trilens_minus_hgb": (_rate(te.y == 0, verdict != "normal"),
                                                _rate(te.y == 0, v_hgb != "normal")),
        "cost_per_1000_trilens_minus_hgb": (_cost(window_costs(ev.costs, te.y, verdict, family)),
                                            _cost(window_costs(ev.costs, te.y, v_hgb, d_hgb[-1]))),
    }
    paired = {k: dict(zip(("value", "ci_low", "ci_high"), paired_difference(
        a, b, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level), strict=True)) for k, (a, b) in pairs.items()}

    # Calibration of the conn model on known-class test windows, before and after temperature scaling
    known = te.y != UNKNOWN
    p_raw = softmax(logits, 1.0)
    cal = {}
    tables = {}
    for label, p in (("before temperature (T=1)", p_raw), (f"after temperature (T={th.temperature:.3f})", probs)):
        conf, correct = p[known].max(1), p[known].argmax(1) == te.y[known]
        e_w, t_w = ece_table(conf, correct, ev.ece_bins, "width")
        e_m, t_m = ece_table(conf, correct, ev.ece_bins, "mass")
        cal[label] = {"ece_equal_width": e_w, "ece_equal_mass": e_m, "items": int(known.sum())}
        tables[label] = t_w
        t_w.with_columns(pl.lit(label).alias("which"), pl.lit("width").alias("scheme")).vstack(
            t_m.with_columns(pl.lit(label).alias("which"), pl.lit("mass").alias("scheme"))).write_csv(
            out / f"calibration_bins_{'after' if 'after' in label else 'before'}.csv")
    reliability_diagram(tables, cfg.paths.outputs / "figures" / "reliability_conn.png",
                        f"Conn Transformer, report_test known-class windows (n={int(known.sum())}, "
                        f"{ev.ece_bins} equal-width bins; counts above bars)")

    # Per-family breakdown for TriLens (failure-analysis input)
    fam = te.meta.select(pl.col("group"), pl.col("category")).with_columns(
        verdict=pl.Series(verdict.astype(str)), reason=pl.Series(reason.astype(str)),
        has_strings=pl.Series(~np.isnan(s_te)))
    per_family = (fam.group_by("group").agg(
        windows=pl.len(), normal=(pl.col("verdict") == "normal").sum(),
        malicious=(pl.col("verdict") == "malicious").sum(), anomalous=(pl.col("verdict") == "anomalous").sum(),
        with_strings=pl.col("has_strings").sum()).sort("group"))
    per_family.write_csv(out / "per_family_trilens.csv")
    reasons = fam.group_by("group", "reason").len().sort("group", "reason")
    reasons.write_csv(out / "reasons_trilens.csv")
    conf_m = pl.DataFrame({"true": te.meta["group"], "pred": [names[i] for i in probs.argmax(1)]}).group_by(
        "true", "pred").len().pivot(on="pred", index="true", values="len").fill_null(0).sort("true")
    conf_m.write_csv(out / "confusion_conn_argmax.csv")

    strings_eval = evaluate_strings(cfg, scorer)
    latency = measure_latency(cfg, scorer, va, th)
    learning_curves(cfg)
    result = EvaluationResult.model_validate(stamp(
        cfg, split="report_test", windows=len(te), thresholds=th, systems=systems, paired=paired, calibration=cal,
        strings=strings_eval, latency=latency, seconds=round(time.time() - t0, 1)))
    write_json(out / "metrics.json", result.model_dump(mode="json"))
    write_tables(cfg, result)
    log_headline(result)
    logger.bind(seconds=result.seconds).info("evaluation written")
    return result


def evaluate_strings(cfg: Config, scorer: Scorer) -> dict[str, object]:
    """String model vs char n-gram LR vs length/entropy control on the string test split (item level)."""
    sset = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    tr, te = sset.filter(pl.col("split") == "train"), sset.filter(pl.col("split") == "test").sort("id")
    y = te["label"].to_numpy()
    clusters = np.where(te["source"] == "umudga", te["group"], te["id"]).astype(str)
    p_model = scorer.string_scores([[t] for t in te["text"].to_list()])
    ngram = bl.char_ngram_lr(tr["text"].to_list(), tr["label"].to_numpy(), cfg.seed)
    shape = bl.shape_lr(tr["text"].to_list(), tr["label"].to_numpy(), cfg.seed)
    from trilens.data.strings import shape_features

    systems = {"ModernBERT-base + LoRA": p_model, "char 2-5-gram LR": ngram.predict_proba(te["text"].to_list())[:, 1],
               "length/entropy LR (control)": shape.predict_proba(shape_features(te["text"].to_list()))[:, 1]}
    ev = cfg.evaluation
    res = {}
    for name, p in systems.items():
        def auroc(idx: np.ndarray, p: np.ndarray = p) -> float:
            return float(roc_auc_score(y[idx], p[idx])) if len(set(y[idx])) == 2 else np.nan

        def f1(idx: np.ndarray, p: np.ndarray = p) -> float:
            return float(f1_score(y[idx], p[idx] >= 0.5, zero_division=0))

        a = cluster_bootstrap(auroc, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)
        f = cluster_bootstrap(f1, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)
        per_source = {src: float(((p >= 0.5) == (y == 1))[(te["source"] == src).to_numpy()].mean())
                      for src in sorted(te["source"].unique().to_list())}
        res[name] = {"auroc": dict(zip(("value", "ci_low", "ci_high"), a, strict=True)),
                     "f1_at_0_5": dict(zip(("value", "ci_low", "ci_high"), f, strict=True)),
                     "precision_at_0_5": float(precision_score(y, p >= 0.5, zero_division=0)),
                     "recall_at_0_5": float(recall_score(y, p >= 0.5, zero_division=0)),
                     "accuracy_by_source": per_source}
    return {"items": te.height, "train_items": tr.height, "dga_test_families_heldout": True, "systems": res}


def measure_latency(cfg: Config, scorer: Scorer, va: WindowSet, th: Thresholds) -> dict[str, object]:
    """Per-window scoring latency (batch of one, warm, CPU) on validation windows: conn, strings, decision."""
    import torch

    from trilens.data.dataset import collate

    n = min(cfg.evaluation.latency_windows, len(va))
    idx = np.random.default_rng(cfg.seed).choice(len(va), n, replace=False)
    strings = [list(x or []) for x in va.meta["strings"].to_list()]
    scorer.cache.clear()
    conn_ms, str_ms, total_ms = [], [], []
    for i in idx:
        t0 = time.perf_counter()
        x, pad, ctx = collate([va.events[i]], va.context[i: i + 1], cfg.data.max_events)
        with torch.inference_mode():
            logits = scorer.conn(x, pad, ctx).numpy()
        t1 = time.perf_counter()
        s = scorer.string_scores([strings[i]])
        t2 = time.perf_counter()
        decide(softmax(logits, th.temperature), s, [[]], th.theta, th.tau_m, th.tau_s)
        t3 = time.perf_counter()
        conn_ms.append((t1 - t0) * 1e3)
        str_ms.append((t2 - t1) * 1e3)
        total_ms.append((t3 - t0) * 1e3)

    def q(v: list[float]) -> dict[str, float]:
        return {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "max": float(np.max(v))}

    import platform

    return {"windows": n, "conn_ms": q(conn_ms), "strings_ms": q(str_ms), "window_total_ms": q(total_ms),
            "threads": torch.get_num_threads(), "machine": platform.processor() or platform.machine(),
            "peak_rss_mb": peak_rss_mb(), "note": "string cache cleared first; repeated strings hit the cache"}


def _fmt(m: Interval, pct: bool = False) -> str:
    k, d = (100, 1) if pct else (1, 3)
    return f"{m.value * k:.{d}f} [{m.ci_low * k:.{d}f}, {m.ci_high * k:.{d}f}]"


def write_tables(cfg: Config, r: EvaluationResult) -> None:
    """Markdown/CSV result tables for the report (outputs/eval/results_table.md, strings_table.md)."""
    out = cfg.paths.outputs / "eval"
    lines = ["| System | Known macro-F1 | Unknown→normal leakage % (primary) | Benign false-escalation % | "
             "Held-out http benign escalated % | OOD AUROC (held-out fam.) | Cost / 1,000 windows | "
             "Escalations / 1,000 |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    for s in r.systems:
        ood = _fmt(s.ood_auroc_heldout) if s.ood_auroc_heldout is not None else "n/a"
        c = s.cost_per_1000
        lines.append(f"| {s.system} | {_fmt(s.known_macro_f1)} | {_fmt(s.unknown_to_normal_leakage, True)} | "
                     f"{_fmt(s.benign_false_escalation, True)} | {_fmt(s.heldout_service_false_escalation, True)}"
                     f" | {ood} | {c.value:.1f} [{c.ci_low:.1f}, {c.ci_high:.1f}] | "
                     f"{s.escalations_per_1000.value:.0f} |")
        rows.append({"system": s.system, **{k: v.value for k, v in s if isinstance(v, Interval)}})
    lines.append("")
    lines.append(f"report_test windows: {r.windows}; 95% cluster-bootstrap intervals (host x hour, "
                 f"{cfg.evaluation.bootstrap_resamples} resamples); thresholds chosen on validation.")
    (out / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    pl.DataFrame(rows).write_csv(out / "results_table.csv")
    sl = ["| String model | AUROC | F1 at 0.5 | Precision | Recall |", "|---|---|---|---|---|"]
    for name, m in r.strings.systems.items():
        sl.append(f"| {name} | {_fmt(m.auroc)} | {_fmt(m.f1_at_0_5)} | {m.precision_at_0_5:.3f} | "
                  f"{m.recall_at_0_5:.3f} |")
    sl.append("")
    sl.append(f"String test items: {r.strings.items} (DGA test families never seen in training).")
    (out / "strings_table.md").write_text("\n".join(sl) + "\n", encoding="utf-8", newline="\n")


def log_headline(r: EvaluationResult) -> None:
    """Log the headline metrics as bound fields: one record per system, one per calibration (ECE) entry.

    Args:
        r: The validated result, as written to outputs/eval/metrics.json.
    """
    for s in r.systems:
        logger.bind(system=s.system, known_macro_f1=s.known_macro_f1.value, leakage=s.unknown_to_normal_leakage.value,
                    cost_per_1000=s.cost_per_1000.value).info("system metrics")
    for label, c in r.calibration.items():
        logger.bind(calibration=label, ece_equal_width=c.ece_equal_width, ece_equal_mass=c.ece_equal_mass).info(
            "conn calibration")
