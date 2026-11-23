"""`trilens evaluate` & `trilens evaluate-final`: core evaluation on report_test, CIC-IDS2017, and frozen final tests.

Thresholds and calibrators come strictly from ``configs/thresholds.json`` (fitted on validation/LOFO only).
Before final freeze, ``sealed_test`` and ``UWF-ZeekData24`` are never read here (enforced by ``SealedSplitError``
and ``DirtyTreeError``). After the single approved ``TRILENS_UNSEAL=final-test just evaluate-final`` writes
``outputs/eval/sealed_receipt.json``, plain ``just evaluate`` verifies the receipt hashes byte-for-byte and runs
in ``frozen_reproduction`` mode, logging grader reads to gitignored ``logs/repro_access.jsonl`` so committed
``outputs/test_access.jsonl`` stays immutable (Spec §4.6).
"""

import re
import time
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from loguru import logger  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402

from trilens.data import cic, uwf, windows  # noqa: E402
from trilens.data.dataset import (  # noqa: E402
    UNKNOWN,
    SealedSplitError,
    WindowSet,
    classes,
    load_windows,
    require_sealed_access,
    verify_sealed_receipt,
    window_set,
    write_sealed_receipt,
)
from trilens.data.ledger import Ledger  # noqa: E402
from trilens.data.traffic_image import load_traffic_images  # noqa: E402
from trilens.data.zeek import split_rejects  # noqa: E402
from trilens.evaluation import baselines as bl  # noqa: E402
from trilens.evaluation.bootstrap import cluster_bootstrap, paired_difference  # noqa: E402
from trilens.evaluation.calibration import ece_table, reliability_diagram, softmax  # noqa: E402
from trilens.evaluation.costs import (  # noqa: E402
    cost_sensitivity_rows,
    naive_baseline_decisions,
    selective_risk_coverage_sweep,
    window_costs_v2,
)
from trilens.evaluation.results import EvaluationResult, Interval  # noqa: E402
from trilens.evaluation.scoring import score_window_set  # noqa: E402
from trilens.pipeline.triage import (  # noqa: E402
    NO_FAMILY,
    OFF,
    Scorer,
    Thresholds,
    _largest_threshold,
    decide,
    load_thresholds,
    operating_point,
)
from trilens.utils.config import Config  # noqa: E402
from trilens.utils.provenance import ReleaseManifest, stamp, write_json  # noqa: E402
from trilens.utils.resources import peak_rss_mb  # noqa: E402

# ---------------------------------------------------------------- metric functions over an index subset


def _macro_f1(y: np.ndarray, pred: np.ndarray, n_cls: int):  # noqa: ANN202
    def f(idx: np.ndarray) -> float:
        k = idx[y[idx] != UNKNOWN]
        return (
            float(f1_score(y[k], pred[k], average="macro", labels=list(range(n_cls)), zero_division=0))
            if len(k)
            else np.nan
        )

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
        return float(per[idx].mean() * 1000.0)

    return f


# ---------------------------------------------------------------- systems


def _system_metrics(
    cfg: Config,
    name: str,
    te: WindowSet,
    probs: np.ndarray,
    decision: tuple[np.ndarray, ...],
    ood_score: np.ndarray | None,
    clusters: np.ndarray,
    *,
    pred_override: np.ndarray | None = None,
) -> dict[str, object]:
    """All window-level metrics of one system with cluster-bootstrap 95% intervals (both S1 primary & S0 literal)."""
    ev = cfg.evaluation
    n_cls = probs.shape[1]
    y = te.y
    verdict, family = decision[0], decision[-1]
    group = te.meta["group"].to_numpy() if "group" in te.meta.columns else np.full(len(y), "normal", dtype=object)
    benign = y == 0
    unknown = y == UNKNOWN
    known_attack = y > 0
    heldout_service = group == f"normal:{cfg.data.heldout_service}"
    pred = pred_override if pred_override is not None else probs.argmax(1)
    escalated = verdict != "normal"
    in_dist = ~unknown

    def ci(fn) -> dict[str, float]:  # noqa: ANN001
        p, lo, hi = cluster_bootstrap(fn, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)
        if not np.isfinite(p):
            return {"value": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        return {"value": p, "ci_low": lo if np.isfinite(lo) else p, "ci_high": hi if np.isfinite(hi) else p}

    c_s1 = window_costs_v2(cfg.cost_scenarios.S1, y, verdict, family)
    c_s0 = window_costs_v2(cfg.cost_scenarios.S0, y, verdict, family)
    c_primary = c_s1 if cfg.cost_scenarios.primary == "S1" else window_costs_v2(cfg.cost_scenarios.get(), y, verdict, family)

    out: dict[str, object] = {
        "system": name,
        "known_macro_f1": ci(_macro_f1(y, pred, n_cls)),
        "unknown_to_normal_leakage": ci(_rate(unknown, verdict == "normal")),
        "benign_false_escalation": ci(_rate(benign, escalated)),
        "heldout_service_false_escalation": ci(_rate(heldout_service, escalated)),
        "known_attack_missed": ci(_rate(known_attack, verdict == "normal")),
        "unknown_named_as_known_family": ci(_rate(unknown, verdict == "malicious")),
        "known_attack_named_correctly": ci(_rate(known_attack, family == y)),
        "cost_per_1000": ci(_cost(c_primary)),
        "cost_s1_per_1000": ci(_cost(c_s1)),
        "cost_s0_per_1000": ci(_cost(c_s0)),
        "escalations_per_1000": ci(lambda idx: float(escalated[idx].mean() * 1000.0)),
    }
    if ood_score is not None and unknown.any() and in_dist.any():
        out["ood_auroc_heldout"] = ci(_auroc(unknown, in_dist, ood_score))
    out["verdicts"] = {v: int((verdict == v).sum()) for v in ("normal", "malicious", "anomalous")}
    return out


def _no_views(n: int) -> tuple[np.ndarray, list[list[str]]]:
    return np.full(n, np.nan), [[] for _ in range(n)]


def _open_world(cfg: Config, p_va: np.ndarray, y_va: np.ndarray, p_te: np.ndarray) -> tuple[np.ndarray, ...]:
    """Single-view system: its own (theta, tau_m) chosen on validation by the same code as TriLens under primary S1."""
    s_va, r_va = _no_views(len(p_va))
    theta, tau_m, _ = operating_point(
        p_va,
        y_va,
        s_va,
        r_va,
        cfg.pipeline.benign_false_escalation_budget,
        0.0,
        cfg.evaluation,
        costs=cfg.cost_scenarios.get(),
    )
    return decide(p_te, *_no_views(len(p_te)), theta, tau_m, OFF)


def _max_prob_rule(cfg: Config, p_va: np.ndarray, y_va: np.ndarray, p_te: np.ndarray) -> tuple[np.ndarray, ...]:
    """The proposal's original baseline rule: argmax class, abstain (anomalous) when max probability < tau."""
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
    return -(m.squeeze(1) + np.log(np.exp(z - m).sum(1)))


# ---------------------------------------------------------------- figures


def _released_epoch(cfg: Config, name: str, df: pl.DataFrame) -> float | None:
    """CSV epoch of the released checkpoint: its manifest name carries the step (text) or the epoch (conn)."""
    path = cfg.paths.checkpoints / "release" / "manifest.json"
    entry = (
        getattr(ReleaseManifest.model_validate_json(path.read_text(encoding="utf-8")), name, None)
        if path.exists()
        else None
    )
    if entry is None:
        return None
    col = "step" if "-step" in entry.selected_from else "epoch"
    m = re.search(rf"{col}(\d+)", entry.selected_from)
    hit = df.filter(pl.col(col) == int(m[1]))["epoch"] if (m and col in df.columns) else []
    return float(hit[0]) if len(hit) else None


def learning_curves(cfg: Config) -> None:
    """Train/validation curves from the per-epoch CSVs, release dashed (outputs/figures/learning_curves.png)."""
    candidates = ("conn", "image", "text", "fusion")
    runs = [(n, cfg.paths.outputs / "training" / f"{n}_epochs.csv") for n in candidates]
    runs = [(n, pl.read_csv(p)) for n, p in runs if p.exists()]
    if not runs:
        return
    fig, axes = plt.subplots(len(runs), 2, figsize=(7.0, 2.2 * len(runs)), squeeze=False)
    for i, (name, df) in enumerate(runs):
        rel = _released_epoch(cfg, name, df)
        ax = axes[i, 0]
        if "train_loss" in df.columns:
            ax.plot(df["epoch"], df["train_loss"], "o-", ms=3, label="train loss")
        if "val_loss" in df.columns:
            ax.plot(df["epoch"], df["val_loss"], "s-", ms=3, label="val loss")
        ax.set(xlabel="epoch", ylabel="loss", title=f"{name}: loss")
        if rel is not None:
            ax.axvline(rel, color="0.4", ls="--", lw=1, label="released")
        ax.legend(fontsize=7)
        ax = axes[i, 1]
        for m in [c for c in df.columns if c.startswith("val_") and c != "val_loss"]:
            ax.plot(df["epoch"], df[m], "o-", ms=3, label=m)
        ax.set(xlabel="epoch", ylabel="metric", title=f"{name}: validation metrics", ylim=(0, 1.02))
        if rel is not None:
            ax.axvline(rel, color="0.4", ls="--", lw=1)
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    path = cfg.paths.outputs / "figures" / "learning_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- cross-dataset zero-shot: CIC-IDS2017


def _load_cic_window_set(cfg: Config, *, floor_1s: bool = False) -> WindowSet | None:
    """Load CIC-IDS2017 windows (native us or 1s-floored for timestamp parity check); 0 ledger items."""
    proc = cfg.paths.processed
    names = classes(cfg)
    if not floor_1s and (proc / "cic_windows.parquet").is_file() and (proc / "cic_events.parquet").is_file():
        meta = pl.read_parquet(proc / "cic_windows.parquet").sort("window_id")
        ev = pl.read_parquet(proc / "cic_events.parquet").sort("window_id", "pos")
        rasters = series = peaks = None
        if (proc / "cic_traffic_images.npz").is_file():
            imgs = load_traffic_images(proc / "cic_traffic_images.npz", meta["window_id"].to_list())
            rasters, series, peaks = imgs.rasters, imgs.series, imgs.periodicity_peak
    else:
        try:
            files = cic.cic_files(cfg.paths.raw_cic2017)
        except FileNotFoundError:
            return None
        df, _ = cic.load_cic_zeek(files, local_nets=cfg.data.cic_local_networks, floor_1s=floor_1s)
        df = df.filter(pl.col("local_orig"))
        meta, ev, imgs = windows.build_windows_with_images(df, cfg.data)
        rasters, series, peaks = imgs.rasters, imgs.series, imgs.periodicity_peak

    # Exclude ambiguous windows for clean binary/open-world scoring (disclosed separately in cic_count_table.csv)
    clean_meta = meta.filter(pl.col("category").is_in(["normal", "attack"])).sort("window_id")
    if clean_meta.height == 0:
        return None
    wids = clean_meta["window_id"].to_list()
    clean_ev = ev.filter(pl.col("window_id").is_in(wids)).sort("window_id", "pos")
    if rasters is not None and len(wids) != meta.height:
        idx_map = {wid: i for i, wid in enumerate(meta["window_id"].to_list())}
        sel = np.array([idx_map[wid] for wid in wids], dtype=np.int64)
        rasters = np.ascontiguousarray(rasters[sel], dtype=np.float32)
        series = np.ascontiguousarray(series[sel], dtype=np.float32) if series is not None else None
        peaks = np.ascontiguousarray(peaks[sel], dtype=np.float32) if peaks is not None else None

    y = np.array(
        [
            0
            if cat == "normal"
            else (
                names.index(mapped)
                if (mapped := cic.CIC_TO_KNOWN_TONIOT.get(str(fam))) in names
                else UNKNOWN
            )
            for cat, fam in clean_meta.select("category", "family").iter_rows()
        ],
        dtype=np.int64,
    )
    return window_set(
        clean_meta,
        clean_ev,
        cfg.data.cic_local_networks,
        y,
        rasters=rasters,
        series=series,
        periodicity_peak=peaks,
    )


def evaluate_cic2017(cfg: Config, scorer: Scorer, th: Thresholds) -> dict[str, object] | None:
    """Zero-shot cross-network evaluation on CIC-IDS2017 + 1s-vs-us timestamp parity check (0 ledger items)."""
    ws_us = _load_cic_window_set(cfg, floor_1s=False)
    if ws_us is None:
        return None
    sb_us = score_window_set(scorer, ws_us, th, cfg)
    ben = ws_us.y == 0
    atk = ws_us.y != 0
    unk = ws_us.y == UNKNOWN
    ood_us = sb_us.ood_distance if scorer.knn is not None else sb_us.ood_energy

    per_fam: dict[str, dict[str, object]] = {}
    fams = ws_us.meta["family"].fill_null("normal").to_numpy()
    for fam in sorted(set(fams.tolist())):
        m = fams == fam
        per_fam[str(fam)] = {
            "windows": int(m.sum()),
            "escalated_rate": float((sb_us.verdict[m] != "normal").mean()),
            "normal": int((sb_us.verdict[m] == "normal").sum()),
            "malicious": int((sb_us.verdict[m] == "malicious").sum()),
            "anomalous": int((sb_us.verdict[m] == "anomalous").sum()),
        }

    # 1s-vs-us timestamp parity check on a deterministic sample (all attack windows + up to 500 benign windows)
    parity_res: dict[str, object] = {"tested": False}
    try:
        ws_1s = _load_cic_window_set(cfg, floor_1s=True)
        if ws_1s is not None and len(ws_1s) == len(ws_us):
            sb_1s = score_window_set(scorer, ws_1s, th, cfg)
            flip_rate = float((sb_us.verdict != sb_1s.verdict).mean())
            parity_res = {
                "tested": True,
                "windows": len(ws_us),
                "verdict_flip_rate": flip_rate,
                "attack_recall_us": float((sb_us.verdict[atk] != "normal").mean()) if atk.any() else float("nan"),
                "attack_recall_1s": float((sb_1s.verdict[atk] != "normal").mean()) if atk.any() else float("nan"),
                "benign_fpr_us": float((sb_us.verdict[ben] != "normal").mean()) if ben.any() else float("nan"),
                "benign_fpr_1s": float((sb_1s.verdict[ben] != "normal").mean()) if ben.any() else float("nan"),
            }
    except Exception as exc:
        parity_res = {"tested": False, "error": str(exc)}

    out = stamp(
        cfg,
        dataset="CIC-IDS2017 (Zenodo doi:10.5281/zenodo.21469685, zero-shot, 0 ledger items)",
        windows=len(ws_us),
        benign_windows=int(ben.sum()),
        attack_windows=int(atk.sum()),
        unseen_family_windows=int(unk.sum()),
        hosts=int(ws_us.meta["orig_h"].n_unique()),
        benign_false_escalation=float((sb_us.verdict[ben] != "normal").mean()) if ben.any() else 0.0,
        attack_detection_rate=float((sb_us.verdict[atk] != "normal").mean()) if atk.any() else 0.0,
        attack_to_normal_leakage=float((sb_us.verdict[atk] == "normal").mean()) if atk.any() else 0.0,
        unseen_to_normal_leakage=float((sb_us.verdict[unk] == "normal").mean()) if unk.any() else 0.0,
        attack_vs_benign_auroc=float(roc_auc_score(atk, 1.0 - sb_us.probs_fused[:, 0])) if (atk.any() and ben.any()) else 0.0,
        ood_auroc_attack_vs_benign=float(roc_auc_score(atk, ood_us)) if (atk.any() and ben.any()) else 0.0,
        cost_s1_per_1000=float(window_costs_v2(cfg.cost_scenarios.S1, ws_us.y, sb_us.verdict, sb_us.family).mean() * 1000.0),
        cost_s0_per_1000=float(window_costs_v2(cfg.cost_scenarios.S0, ws_us.y, sb_us.verdict, sb_us.family).mean() * 1000.0),
        per_family=per_fam,
        timestamp_1s_vs_us_parity=parity_res,
    )
    write_json(cfg.paths.outputs / "eval" / "cic2017_eval.json", out)
    logger.bind(
        windows=len(ws_us),
        attack_recall=round(float(out["attack_detection_rate"]), 4),
        benign_fpr=round(float(out["benign_false_escalation"]), 4),
    ).info("CIC-IDS2017 zero-shot evaluation written")
    return out


# ---------------------------------------------------------------- sealed_test + UWF-ZeekData24 single-process freeze


def _evaluate_sealed_bundle(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    *,
    tr: WindowSet,
    va: WindowSet,
    ledger: Ledger,
    mode: Literal["final_unseal", "frozen_reproduction"],
) -> tuple[dict[str, object], dict[str, object] | None]:
    """Evaluate ``sealed_test`` and ``UWF-ZeekData24`` in one process (1 read each)."""
    out_dir = cfg.paths.outputs / "eval"
    names = classes(cfg)
    # Entry evaluate_final() already enforced clean git tree before any sealed read/write; do not re-check after
    # writing outputs/test_access.jsonl and outputs/eval/sealed_metrics.json inside this single atomic bundle.
    te_s = load_windows(cfg, ("sealed_test",), purpose=f"sealed-final-evaluation ({mode})", check_clean_tree=False)
    hour = (te_s.meta["slot"] * cfg.data.window_seconds // 3600).cast(pl.String)
    clusters = (te_s.meta["orig_h"] + "|" + hour).to_numpy()

    sb = score_window_set(scorer, te_s, th, cfg)
    ood = sb.ood_distance if scorer.knn is not None else sb.ood_energy
    systems = [
        _system_metrics(cfg, "TriLens (tri-modal + Tier 0/1)", te_s, sb.probs_fused, (sb.verdict, sb.family), ood, clusters)
    ]

    x_tr, x_va, x_te = (bl.window_aggregates(w) for w in (tr, va, te_s))
    hgb = bl.fit_hgb(x_tr, tr.y, cfg.seed, ledger=ledger, ids=tr.meta["window_id"].to_list())
    p_va, p_te = bl.proba_full(hgb, x_va, len(names)), bl.proba_full(hgb, x_te, len(names))
    d_hgb = _open_world(cfg, p_va, va.y, p_te)
    systems.append(_system_metrics(cfg, "HGB on window aggregates (same procedure)", te_s, p_te, d_hgb, 1.0 - p_te.max(1), clusters))
    systems.append(
        _system_metrics(
            cfg,
            "HGB + max-probability threshold (proposal literal)",
            te_s,
            p_te,
            _max_prob_rule(cfg, p_va, va.y, p_te),
            1.0 - p_te.max(1),
            clusters,
        )
    )

    known = te_s.y != UNKNOWN
    e_w, _ = ece_table(sb.probs_fused[known].max(1), sb.probs_fused[known].argmax(1) == te_s.y[known], cfg.evaluation.ece_bins, "width")
    e_m, _ = ece_table(sb.probs_fused[known].max(1), sb.probs_fused[known].argmax(1) == te_s.y[known], cfg.evaluation.ece_bins, "mass")
    sealed_out = stamp(
        cfg,
        split="sealed_test",
        mode=mode,
        windows=len(te_s),
        systems=systems,
        calibration={"fused_after": {"ece_equal_width": e_w, "ece_equal_mass": e_m, "items": int(known.sum())}},
    )
    write_json(out_dir / "sealed_metrics.json", sealed_out)

    # UWF-ZeekData24 (conn + image active, Text = [ABSENT])
    uwf_paths = sorted(cfg.paths.raw_uwf.glob("*.csv")) + sorted(cfg.paths.raw_uwf.glob("*.parquet"))
    uwf_out: dict[str, object] | None = None
    if uwf_paths:
        raw_uwf = uwf.scan_uwf(
            uwf_paths,
            cfg=cfg,
            purpose=f"uwf-final-evaluation ({mode})",
            check_clean_tree=False,
        ).collect(engine="streaming")
        df_u, rej_u = split_rejects(raw_uwf, "uwf_zeekdata24")
        u_meta, u_ev, u_imgs = windows.build_windows_with_images(df_u, cfg.data)
        u_clean = u_meta.filter(pl.col("category").is_in(["normal", "attack"])).sort("window_id")
        if u_clean.height > 0:
            u_wids = u_clean["window_id"].to_list()
            u_ev_c = u_ev.filter(pl.col("window_id").is_in(u_wids)).sort("window_id", "pos")
            idx_map = {wid: i for i, wid in enumerate(u_imgs.window_ids)}
            sel = np.array([idx_map[wid] for wid in u_wids], dtype=np.int64)
            u_y = np.where(u_clean["category"].to_numpy() == "normal", 0, UNKNOWN).astype(np.int64)
            ws_u = window_set(
                u_clean,
                u_ev_c,
                cfg.data.local_networks,
                u_y,
                rasters=np.ascontiguousarray(u_imgs.rasters[sel], dtype=np.float32),
                series=np.ascontiguousarray(u_imgs.series[sel], dtype=np.float32),
                periodicity_peak=np.ascontiguousarray(u_imgs.periodicity_peak[sel], dtype=np.float32),
            )
            sb_u = score_window_set(scorer, ws_u, th, cfg)
            ben_u = ws_u.y == 0
            atk_u = ws_u.y != 0
            ood_u = sb_u.ood_distance if scorer.knn is not None else sb_u.ood_energy
            tactics = u_clean["family"].fill_null("benign").to_numpy()
            per_tactic = {
                str(t): {
                    "windows": int((tactics == t).sum()),
                    "escalated_rate": float((sb_u.verdict[tactics == t] != "normal").mean()),
                    "normal": int((sb_u.verdict[tactics == t] == "normal").sum()),
                    "malicious": int((sb_u.verdict[tactics == t] == "malicious").sum()),
                    "anomalous": int((sb_u.verdict[tactics == t] == "anomalous").sum()),
                }
                for t in sorted(set(tactics.tolist()))
            }
            uwf_out = stamp(
                cfg,
                dataset="UWF-ZeekData24",
                mode=mode,
                files=len(uwf_paths),
                rows=df_u.height,
                rejects=rej_u,
                windows=len(ws_u),
                hosts=int(u_clean["orig_h"].n_unique()),
                benign_windows=int(ben_u.sum()),
                attack_windows=int(atk_u.sum()),
                benign_false_escalation=float((sb_u.verdict[ben_u] != "normal").mean()) if ben_u.any() else 0.0,
                attack_detection_rate=float((sb_u.verdict[atk_u] != "normal").mean()) if atk_u.any() else 0.0,
                attack_to_normal_leakage=float((sb_u.verdict[atk_u] == "normal").mean()) if atk_u.any() else 0.0,
                ood_auroc_attack_vs_benign=float(roc_auc_score(atk_u, ood_u)) if (atk_u.any() and ben_u.any()) else 0.0,
                cost_s1_per_1000=float(
                    window_costs_v2(cfg.cost_scenarios.S1, ws_u.y, sb_u.verdict, sb_u.family).mean() * 1000.0
                ),
                cost_s0_per_1000=float(
                    window_costs_v2(cfg.cost_scenarios.S0, ws_u.y, sb_u.verdict, sb_u.family).mean() * 1000.0
                ),
                per_tactic=per_tactic,
            )
            write_json(out_dir / "uwf_metrics.json", uwf_out)
    return sealed_out, uwf_out


UWF_POSTHOC_LOCAL_NETS: tuple[str, ...] = ("143.88.0.0/16", "172.28.0.0/16")


def evaluate_uwf_posthoc_localnets(
    cfg: Config,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
) -> dict[str, object] | None:
    """Post-hoc frozen-model deployment diagnostic on UWF-ZeekData24 with operator ``--local-nets``.

    Strictly requires a verified ``outputs/eval/sealed_receipt.json`` (``frozen_reproduction`` mode),
    never modifies any checkpoint, threshold, rule, or primary ``uwf_metrics.json``, and logs its read
    strictly to gitignored ``logs/repro_access.jsonl`` so ``outputs/test_access.jsonl`` stays immutable.
    """
    verified, receipt = verify_sealed_receipt(cfg)
    if not verified or receipt is None:
        raise SealedSplitError("post-hoc UWF diagnostic requires a verified sealed_receipt.json")
    uwf_paths = sorted(cfg.paths.raw_uwf.glob("*.csv")) + sorted(cfg.paths.raw_uwf.glob("*.parquet"))
    if not uwf_paths:
        return None
    scorer_obj = scorer or Scorer(cfg)
    th_obj = th or load_thresholds(cfg.pipeline.thresholds_file)
    raw_uwf = uwf.scan_uwf(
        uwf_paths,
        cfg=cfg,
        purpose="uwf-posthoc-local-nets-diagnostic (frozen_reproduction)",
        check_clean_tree=False,
    ).collect(engine="streaming")
    df_u, rej_u = split_rejects(raw_uwf, "uwf_zeekdata24_posthoc")
    df_post = df_u.with_columns(
        local_orig=pl.lit(None, dtype=pl.Boolean),
        local_resp=pl.lit(None, dtype=pl.Boolean),
    )
    local_nets = list(UWF_POSTHOC_LOCAL_NETS)
    post_data_cfg = cfg.data.model_copy(update={"local_networks": local_nets})
    u_meta, u_ev, u_imgs = windows.build_windows_with_images(df_post, post_data_cfg)
    u_clean = u_meta.filter(pl.col("category").is_in(["normal", "attack"])).sort("window_id")
    if u_clean.height == 0:
        return None
    u_wids = u_clean["window_id"].to_list()
    u_ev_c = u_ev.filter(pl.col("window_id").is_in(u_wids)).sort("window_id", "pos")
    idx_map = {wid: i for i, wid in enumerate(u_imgs.window_ids)}
    sel = np.array([idx_map[wid] for wid in u_wids], dtype=np.int64)
    u_y = np.where(u_clean["category"].to_numpy() == "normal", 0, UNKNOWN).astype(np.int64)
    ws_u = window_set(
        u_clean,
        u_ev_c,
        local_nets,
        u_y,
        rasters=np.ascontiguousarray(u_imgs.rasters[sel], dtype=np.float32),
        series=np.ascontiguousarray(u_imgs.series[sel], dtype=np.float32),
        periodicity_peak=np.ascontiguousarray(u_imgs.periodicity_peak[sel], dtype=np.float32),
    )
    sb_u = score_window_set(scorer_obj, ws_u, th_obj, cfg)
    ben_u = ws_u.y == 0
    atk_u = ws_u.y != 0
    ood_u = sb_u.ood_distance if scorer_obj.knn is not None else sb_u.ood_energy
    tactics = u_clean["family"].fill_null("benign").to_numpy()
    per_tactic = {
        str(t): {
            "windows": int((tactics == t).sum()),
            "escalated_rate": float((sb_u.verdict[tactics == t] != "normal").mean()),
            "normal": int((sb_u.verdict[tactics == t] == "normal").sum()),
            "malicious": int((sb_u.verdict[tactics == t] == "malicious").sum()),
            "anomalous": int((sb_u.verdict[tactics == t] == "anomalous").sum()),
        }
        for t in sorted(set(tactics.tolist()))
    }
    out = stamp(
        cfg,
        dataset="UWF-ZeekData24",
        mode="frozen_reproduction",
        diagnostic_kind="posthoc_operator_local_nets",
        model_or_threshold_changed=False,
        sealed_receipt_git_sha=receipt.git_sha,
        local_networks_override=local_nets,
        files=len(uwf_paths),
        raw_unique_uids=int(df_u.height + sum(rej_u.values())),
        rows=df_u.height,
        rejects=rej_u,
        windows_total=u_meta.height,
        windows_ambiguous_excluded=int(u_meta.height - u_clean.height),
        windows=len(ws_u),
        hosts=int(u_clean["orig_h"].n_unique()),
        benign_windows=int(ben_u.sum()),
        attack_windows=int(atk_u.sum()),
        benign_false_escalation=float((sb_u.verdict[ben_u] != "normal").mean()) if ben_u.any() else 0.0,
        attack_detection_rate=float((sb_u.verdict[atk_u] != "normal").mean()) if atk_u.any() else 0.0,
        attack_to_normal_leakage=float((sb_u.verdict[atk_u] == "normal").mean()) if atk_u.any() else 0.0,
        ood_auroc_attack_vs_benign=float(roc_auc_score(atk_u, ood_u)) if (atk_u.any() and ben_u.any()) else 0.0,
        cost_s1_per_1000=float(
            window_costs_v2(cfg.cost_scenarios.S1, ws_u.y, sb_u.verdict, sb_u.family).mean() * 1000.0
        ),
        cost_s0_per_1000=float(
            window_costs_v2(cfg.cost_scenarios.S0, ws_u.y, sb_u.verdict, sb_u.family).mean() * 1000.0
        ),
        verdicts={
            "normal": int((sb_u.verdict == "normal").sum()),
            "malicious": int((sb_u.verdict == "malicious").sum()),
            "anomalous": int((sb_u.verdict == "anomalous").sum()),
        },
        per_tactic=per_tactic,
        note=(
            "Post-hoc deployment-parameter diagnostic using the exact frozen model and thresholds from "
            "sealed_receipt.json. Blind primary uwf_metrics.json (21 benign / 0 attack) trusted UWF's "
            "local_orig column, which on unseal was false on 95,849/95,871 campus 143.88.0.0/16 rows "
            "because the UWF Zeek sensor did not configure 143.88.0.0/16 in Site::local_nets. "
            "Duplicate-only label_binary UIDs (282 unique UIDs) remain excluded as bad_label."
        ),
    )
    write_json(cfg.paths.outputs / "eval" / "uwf_posthoc_localnets.json", out)
    return out


def evaluate_final(cfg: Config) -> dict[str, object]:
    """One-time single-process frozen evaluation of ``sealed_test`` + ``UWF-ZeekData24`` on a clean git tree.

    Requires ``TRILENS_UNSEAL=final-test`` and an empty ``git status --porcelain``. Logs literally 1 read of
    ``sealed_test`` and 1 read of ``uwf_zeekdata24`` to ``outputs/test_access.jsonl`` and writes
    ``outputs/eval/sealed_receipt.json`` so subsequent grader ``just evaluate`` runs reproduce cleanly in
    ``frozen_reproduction`` mode without touching ``outputs/test_access.jsonl``.
    """
    mode = require_sealed_access(cfg, "sealed_test", check_clean_tree=True)
    scorer = Scorer(cfg)
    th = load_thresholds(cfg.pipeline.thresholds_file)
    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    tr = load_windows(cfg, ("train",), purpose="final-baseline-fit")
    va = load_windows(cfg, ("val",), purpose="final-baseline-thresholds")
    sealed_out, uwf_out = _evaluate_sealed_bundle(cfg, scorer, th, tr=tr, va=va, ledger=ledger, mode=mode)
    if mode == "final_unseal":
        datasets = ["sealed_test"] + (["uwf_zeekdata24"] if uwf_out is not None else [])
        write_sealed_receipt(cfg, datasets=datasets)
    return {"mode": mode, "sealed_test": sealed_out, "uwf_zeekdata24": uwf_out}


# ---------------------------------------------------------------- main evaluate


def evaluate(cfg: Config) -> EvaluationResult:
    """Run core evaluation on ``report_test`` + CIC-IDS2017 (+ frozen sealed reproduction if receipt verified)."""
    t0 = time.time()
    frozen_repro, _ = verify_sealed_receipt(cfg)
    ev, out = cfg.evaluation, cfg.paths.outputs / "eval"
    out.mkdir(parents=True, exist_ok=True)
    names = classes(cfg)
    th: Thresholds = load_thresholds(cfg.pipeline.thresholds_file)
    scorer = Scorer(cfg)
    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)

    tr = load_windows(cfg, ("train",), purpose="baseline-fit")
    va = load_windows(cfg, ("val",), purpose="baseline-thresholds")
    te = load_windows(cfg, ("report_test",), purpose="report_test evaluation")
    hour = (te.meta["slot"] * cfg.data.window_seconds // 3600).cast(pl.String)
    clusters = (te.meta["orig_h"] + "|" + hour).to_numpy()

    # 1. TriLens (full tri-modal + Tier 0/1) and Conn-only ablation
    sb_te = score_window_set(scorer, te, th, cfg)
    ood_te = sb_te.ood_distance if scorer.knn is not None else sb_te.ood_energy
    systems = [
        _system_metrics(
            cfg,
            "TriLens (tri-modal + Tier 0/1)",
            te,
            sb_te.probs_fused,
            (sb_te.verdict, sb_te.family),
            ood_te,
            clusters,
        )
    ]
    sb_va_conn = score_window_set(scorer, va, th, cfg, use_image=False, use_text=False, use_rules=False, use_tier1=False)
    systems.append(
        _system_metrics(
            cfg,
            "Conn Transformer only",
            te,
            sb_te.probs_conn,
            _open_world(cfg, sb_va_conn.probs_conn, va.y, sb_te.probs_conn),
            _energy(sb_te.logits_conn, th.temperature),
            clusters,
        )
    )

    # 2. Fair baselines (ALL ledger-checked!) + naive baselines + shortcut controls
    tr_ids = tr.meta["window_id"].to_list()
    x_tr, x_va, x_te = (bl.window_aggregates(w) for w in (tr, va, te))
    hgb = bl.fit_hgb(x_tr, tr.y, cfg.seed, ledger=ledger, ids=tr_ids)
    p_va, p_te = bl.proba_full(hgb, x_va, len(names)), bl.proba_full(hgb, x_te, len(names))
    d_hgb = _open_world(cfg, p_va, va.y, p_te)
    v_hgb, f_hgb = d_hgb[0], d_hgb[-1]
    systems.append(
        _system_metrics(
            cfg, "HGB on window aggregates (same procedure)", te, p_te, d_hgb, 1.0 - p_te.max(1), clusters
        )
    )
    systems.append(
        _system_metrics(
            cfg,
            "HGB + max-probability threshold (proposal literal)",
            te,
            p_te,
            _max_prob_rule(cfg, p_va, va.y, p_te),
            1.0 - p_te.max(1),
            clusters,
        )
    )
    p_all_norm = np.zeros((len(te), len(names)), dtype=np.float64)
    p_all_norm[:, 0] = 1.0
    for naive_name, (v_n, f_n) in naive_baseline_decisions(sb_te.probs_fused).items():
        if naive_name.startswith("Always-Normal"):
            n_probs, n_pred = p_all_norm, np.zeros(len(te), dtype=np.int64)
        elif naive_name.startswith("Always-Anomalous"):
            n_probs, n_pred = p_all_norm, np.full(len(te), NO_FAMILY, dtype=np.int64)
        else:
            n_probs, n_pred = sb_te.probs_fused, None
        systems.append(
            _system_metrics(cfg, naive_name, te, n_probs, (v_n, f_n), None, clusters, pred_override=n_pred)
        )

    log_n_va, log_n_te = va.context[:, 0], te.context[:, 0]
    t_count = bl.count_rule_threshold(log_n_va[va.y == 0], cfg.pipeline.benign_false_escalation_budget)
    v_count = np.where(log_n_te >= t_count, "anomalous", "normal").astype(object)
    p_count = np.zeros((len(te), len(names)))
    p_count[:, 0] = 1.0
    systems.append(
        _system_metrics(cfg, "Event-count rule (control)", te, p_count, (v_count, np.full(len(te), NO_FAMILY)), log_n_te, clusters)
    )
    for label, feats in (
        ("Identifier-only HGB (control)", bl.identifier_features),
        ("View-presence-only HGB (control)", bl.presence_features),
    ):
        f_tr, f_va, f_te = (feats(w) for w in (tr, va, te))
        hgb_c = bl.fit_hgb(f_tr, tr.y, cfg.seed, ledger=ledger, ids=tr_ids)
        p_c_te = bl.proba_full(hgb_c, f_te, len(names))
        d_c = _open_world(cfg, bl.proba_full(hgb_c, f_va, len(names)), va.y, p_c_te)
        systems.append(_system_metrics(cfg, label, te, p_c_te, d_c, 1.0 - p_c_te.max(1), clusters))
    hgb_sh = bl.fit_hgb(x_tr, tr.y, cfg.seed, shuffle=True, ledger=ledger, ids=tr_ids)
    p_sh_te = bl.proba_full(hgb_sh, x_te, len(names))
    d_sh = _open_world(cfg, bl.proba_full(hgb_sh, x_va, len(names)), va.y, p_sh_te)
    systems.append(_system_metrics(cfg, "Shuffled-label HGB (control)", te, p_sh_te, d_sh, 1.0 - p_sh_te.max(1), clusters))

    # 3. Paired differences TriLens vs HGB (same resampled clusters) under BOTH S1 and S0
    n_cls = len(names)
    pairs = {
        "known_macro_f1_trilens_minus_hgb": (_macro_f1(te.y, sb_te.probs_fused.argmax(1), n_cls), _macro_f1(te.y, p_te.argmax(1), n_cls)),
        "leakage_trilens_minus_hgb": (_rate(te.y == UNKNOWN, sb_te.verdict == "normal"), _rate(te.y == UNKNOWN, v_hgb == "normal")),
        "benign_escalation_trilens_minus_hgb": (_rate(te.y == 0, sb_te.verdict != "normal"), _rate(te.y == 0, v_hgb != "normal")),
        "cost_per_1000_trilens_minus_hgb": (
            _cost(window_costs_v2(cfg.cost_scenarios.S1, te.y, sb_te.verdict, sb_te.family)),
            _cost(window_costs_v2(cfg.cost_scenarios.S1, te.y, v_hgb, f_hgb)),
        ),
        "cost_s0_per_1000_trilens_minus_hgb": (
            _cost(window_costs_v2(cfg.cost_scenarios.S0, te.y, sb_te.verdict, sb_te.family)),
            _cost(window_costs_v2(cfg.cost_scenarios.S0, te.y, v_hgb, f_hgb)),
        ),
    }
    paired = {
        k: dict(zip(("value", "ci_low", "ci_high"), paired_difference(a, b, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level), strict=True))
        for k, (a, b) in pairs.items()
    }

    # 4. Cost sensitivity (S0-S4) & Selective Risk-Coverage curves (Rubric 4b / 4c)
    sens_rows = cost_sensitivity_rows(cfg.cost_scenarios, "TriLens (tri-modal + Tier 0/1)", te.y, sb_te.verdict, sb_te.family)
    sens_rows += cost_sensitivity_rows(cfg.cost_scenarios, "HGB on window aggregates (same procedure)", te.y, v_hgb, f_hgb)
    pl.DataFrame(sens_rows).write_csv(out / "cost_sensitivity.csv")

    sb_va_full = score_window_set(scorer, va, th, cfg)
    ood_va = sb_va_full.ood_distance if scorer.knn is not None else sb_va_full.ood_energy
    rc_tri = selective_risk_coverage_sweep(
        va.y, sb_va_full.probs_fused, te.y, sb_te.probs_fused, cfg.cost_scenarios,
        system="TriLens", ood_val=ood_va, ood_eval=ood_te,
    )
    rc_hgb = selective_risk_coverage_sweep(va.y, p_va, te.y, p_te, cfg.cost_scenarios, system="HGB")
    pl.concat([rc_tri, rc_hgb]).write_csv(out / "risk_coverage.csv")

    # 5. Calibration before/after sign-verified Bias+Temp on known-class report_test windows
    known = te.y != UNKNOWN
    p_raw = softmax(sb_te.logits_fused, 1.0)
    cal = {}
    tables = {}
    for label, p in (("before calibration (raw)", p_raw), (f"after calibration (T={th.temperature:.3f})", sb_te.probs_fused)):
        conf, correct = p[known].max(1), p[known].argmax(1) == te.y[known]
        e_w, t_w = ece_table(conf, correct, ev.ece_bins, "width")
        e_m, t_m = ece_table(conf, correct, ev.ece_bins, "mass")
        cal[label] = {"ece_equal_width": e_w, "ece_equal_mass": e_m, "items": int(known.sum())}
        tables[label] = t_w
        t_w.with_columns(pl.lit(label).alias("which"), pl.lit("width").alias("scheme")).vstack(
            t_m.with_columns(pl.lit(label).alias("which"), pl.lit("mass").alias("scheme"))
        ).write_csv(out / f"calibration_bins_{'after' if 'after' in label else 'before'}.csv")
    reliability_diagram(
        tables,
        cfg.paths.outputs / "figures" / "reliability_conn.png",
        f"TriLens calibration, report_test known-class windows (n={int(known.sum())}, {ev.ece_bins} bins)",
    )

    # 6. Per-family breakdown & confusion matrix
    fam = te.meta.select(pl.col("group"), pl.col("category")).with_columns(
        verdict=pl.Series(sb_te.verdict.astype(str)),
        reason=pl.Series(sb_te.reason.astype(str)),
        has_strings=pl.Series(~np.isnan(sb_te.q_text)),
    )
    per_family = (
        fam.group_by("group")
        .agg(
            windows=pl.len(),
            normal=(pl.col("verdict") == "normal").sum(),
            malicious=(pl.col("verdict") == "malicious").sum(),
            anomalous=(pl.col("verdict") == "anomalous").sum(),
            with_strings=pl.col("has_strings").sum(),
        )
        .sort("group")
    )
    per_family.write_csv(out / "per_family_trilens.csv")
    fam.group_by("group", "reason").len().sort("group", "reason").write_csv(out / "reasons_trilens.csv")
    conf_m = (
        pl.DataFrame({"true": te.meta["group"], "pred": [names[i] for i in sb_te.probs_fused.argmax(1)]})
        .group_by("true", "pred")
        .len()
        .pivot(on="pred", index="true", values="len")
        .fill_null(0)
        .sort("true")
    )
    conf_cols = ["true", *[c for c in names if c in conf_m.columns], *sorted(set(conf_m.columns) - {"true", *names})]
    conf_m.select(conf_cols).write_csv(out / "confusion_conn_argmax.csv")

    strings_eval = evaluate_strings(cfg, scorer, ledger)
    evaluate_cic2017(cfg, scorer, th)
    if frozen_repro:
        _evaluate_sealed_bundle(cfg, scorer, th, tr=tr, va=va, ledger=ledger, mode="frozen_reproduction")
        evaluate_uwf_posthoc_localnets(cfg, scorer, th)

    latency = measure_latency(cfg, scorer, va, th)
    learning_curves(cfg)
    result = EvaluationResult.model_validate(
        stamp(
            cfg,
            split="report_test",
            windows=len(te),
            thresholds=th,
            systems=systems,
            paired=paired,
            calibration=cal,
            strings=strings_eval,
            latency=latency,
            seconds=round(time.time() - t0, 1),
            cost_scenario_primary=cfg.cost_scenarios.primary,
            frozen_reproduction=frozen_repro,
        )
    )
    write_json(out / "metrics.json", result.model_dump(mode="json"))
    write_tables(cfg, result)
    log_headline(result)
    logger.bind(seconds=result.seconds, frozen_repro=frozen_repro).info("evaluation written")
    return result


def compare(cfg: Config) -> dict[str, object]:
    """Run TriLens vs baselines side-by-side comparison and write ``outputs/eval/comparison_summary.json``."""
    from trilens.evaluation.compare import run_compare

    return run_compare(cfg)


def evaluate_strings(cfg: Config, scorer: Scorer, ledger: Ledger | None = None) -> dict[str, object]:
    """String model vs char n-gram LR vs length/entropy control on the value-disjoint string test split."""
    from trilens.models.text import score_strings

    sset = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    tr, te = sset.filter(pl.col("split") == "train"), sset.filter(pl.col("split") == "test").sort("id")
    y = te["label"].to_numpy()
    clusters = np.where(te["source"] == "umudga", te["group"], te["id"]).astype(str)
    # Score all test strings directly with ModernBERT+LoRA (bypassing window-level A002 ignore_string filtering
    # so item-level evaluation covers 100% of strings without NaN drops).
    if scorer.text is not None and scorer.tok is not None:
        p_model = np.asarray(
            score_strings(scorer.text, scorer.tok, te["text"].to_list(), cfg.finetune.max_length),
            dtype=np.float64,
        )
    else:
        p_model = np.full(te.height, 0.5, dtype=np.float64)
    tr_ids = tr["id"].to_list()
    ngram = bl.char_ngram_lr(tr["text"].to_list(), tr["label"].to_numpy(), cfg.seed, ledger=ledger, ids=tr_ids)
    shape = bl.shape_lr(tr["text"].to_list(), tr["label"].to_numpy(), cfg.seed, ledger=ledger, ids=tr_ids)
    from trilens.data.strings import shape_features

    systems = {
        "ModernBERT-base + LoRA": p_model,
        "char 2-5-gram LR": ngram.predict_proba(te["text"].to_list())[:, 1],
        "length/entropy LR (control)": shape.predict_proba(shape_features(te["text"].to_list()))[:, 1],
    }
    ev = cfg.evaluation
    res = {}
    for name, p in systems.items():

        def auroc(idx: np.ndarray, p: np.ndarray = p) -> float:
            return float(roc_auc_score(y[idx], p[idx])) if len(set(y[idx])) == 2 else np.nan

        def f1(idx: np.ndarray, p: np.ndarray = p) -> float:
            return float(f1_score(y[idx], p[idx] >= 0.5, zero_division=0))

        a = cluster_bootstrap(auroc, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)
        f = cluster_bootstrap(f1, clusters, ev.bootstrap_resamples, cfg.seed, ev.ci_level)
        per_source = {
            src: float(((p >= 0.5) == (y == 1))[(te["source"] == src).to_numpy()].mean())
            for src in sorted(te["source"].unique().to_list())
        }
        res[name] = {
            "auroc": dict(zip(("value", "ci_low", "ci_high"), a, strict=True)),
            "f1_at_0_5": dict(zip(("value", "ci_low", "ci_high"), f, strict=True)),
            "precision_at_0_5": float(precision_score(y, p >= 0.5, zero_division=0)),
            "recall_at_0_5": float(recall_score(y, p >= 0.5, zero_division=0)),
            "accuracy_by_source": per_source,
        }
    return {"items": te.height, "train_items": tr.height, "dga_test_families_heldout": True, "systems": res}


def measure_latency(cfg: Config, scorer: Scorer, va: WindowSet, th: Thresholds) -> dict[str, object]:
    """Per-window scoring latency (batch of one, warm, CPU) on validation windows: conn, strings, decision."""
    import platform

    import torch

    from trilens.data.dataset import collate

    n = min(cfg.evaluation.latency_windows, len(va))
    idx = np.random.default_rng(cfg.seed).choice(len(va), n, replace=False)
    strings = [list(x or []) for x in va.meta["strings"].to_list()]
    scorer.cache.clear()
    conn_ms, str_ms, total_ms = [], [], []
    for i in idx:
        t0 = time.perf_counter()
        x, pad, ctx = collate([va.events[i]], va.context[i : i + 1], cfg.data.max_events)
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

    return {
        "windows": n,
        "conn_ms": q(conn_ms),
        "strings_ms": q(str_ms),
        "window_total_ms": q(total_ms),
        "threads": torch.get_num_threads(),
        "machine": platform.processor() or platform.machine(),
        "peak_rss_mb": peak_rss_mb(),
        "note": "string cache cleared first; repeated strings hit the LRU cache",
    }


def _fmt(m: Interval, pct: bool = False) -> str:
    k, d = (100, 1) if pct else (1, 3)
    return f"{m.value * k:.{d}f} [{m.ci_low * k:.{d}f}, {m.ci_high * k:.{d}f}]"


def write_tables(cfg: Config, r: EvaluationResult) -> None:
    """Markdown/CSV result tables for the report (outputs/eval/results_table.md, strings_table.md)."""
    out = cfg.paths.outputs / "eval"
    lines = [
        "| System | Known macro-F1 | Unknown->normal leakage % (primary) | Benign false-escalation % | "
        "Held-out http benign % | OOD AUROC | Cost S1 / 1k (primary) | Cost S0 / 1k (literal) | Escalations / 1k |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = []
    for s in r.systems:
        ood = _fmt(s.ood_auroc_heldout) if s.ood_auroc_heldout is not None else "n/a"
        c1 = s.cost_s1_per_1000 or s.cost_per_1000
        c0 = s.cost_s0_per_1000 or s.cost_per_1000
        lines.append(
            f"| {s.system} | {_fmt(s.known_macro_f1)} | {_fmt(s.unknown_to_normal_leakage, True)} | "
            f"{_fmt(s.benign_false_escalation, True)} | {_fmt(s.heldout_service_false_escalation, True)} | "
            f"{ood} | {c1.value:.1f} [{c1.ci_low:.1f}, {c1.ci_high:.1f}] | "
            f"{c0.value:.1f} [{c0.ci_low:.1f}, {c0.ci_high:.1f}] | {s.escalations_per_1000.value:.0f} |"
        )
        rows.append({"system": s.system, **{k: v.value for k, v in s if isinstance(v, Interval)}})
    lines.append("")
    lines.append(
        f"report_test windows: {r.windows}; 95% cluster-bootstrap intervals (host x hour, "
        f"{cfg.evaluation.bootstrap_resamples} resamples); thresholds chosen on validation/LOFO under S1."
    )
    (out / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    pl.DataFrame(rows).write_csv(out / "results_table.csv")

    sl = ["| String model | AUROC | F1 at 0.5 | Precision | Recall |", "|---|---|---|---|---|"]
    for name, m in r.strings.systems.items():
        sl.append(
            f"| {name} | {_fmt(m.auroc)} | {_fmt(m.f1_at_0_5)} | {m.precision_at_0_5:.3f} | {m.recall_at_0_5:.3f} |"
        )
    sl.append("")
    sl.append(f"String test items: {r.strings.items} (DGA test families never seen in training; hard negatives included).")
    (out / "strings_table.md").write_text("\n".join(sl) + "\n", encoding="utf-8", newline="\n")


def log_headline(r: EvaluationResult) -> None:
    """Log the headline metrics as bound fields: one record per system, one per calibration (ECE) entry."""
    for s in r.systems:
        logger.bind(
            system=s.system,
            known_macro_f1=s.known_macro_f1.value,
            leakage=s.unknown_to_normal_leakage.value,
            cost_per_1000=s.cost_per_1000.value,
        ).info("system metrics")
    for label, c in r.calibration.items():
        logger.bind(
            calibration=label,
            ece_equal_width=c.ece_equal_width,
            ece_equal_mass=c.ece_equal_mass,
        ).info("conn calibration")
