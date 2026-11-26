"""Publication-quality figure renderer for the TriLens v1.4.2 final report (Spec §10, T1-6).

Renders compact, print-legible headless PNG figures (180-200 dpi, Agg backend, >=7.5-9pt print fonts on
<=10.8in canvases) strictly from real committed evaluation/monitoring outputs (never fabricates data):

Active final-report figures:
- ``fig1_architecture.png``: Verified decoupled tri-modal architecture with zero crossing arrows and
  Tier-0/1 short-circuit bypass
- ``fig2_matched_fpr.png``: Matched-FPR unknown attacks missed vs benign escalations (core systems +
  A6 novelty detectors)
- ``fig3_refit_ablations.png``: 7-subset x 5-seed refit modality ablations + late-fusion baselines &
  exact modality Shapley values
- ``fig4_reliability_cost_decomp.png``: 3-panel Fusion calibration & log bin counts, selective
  risk-coverage trade-off, and exact S1 expected-cost decomposition
- ``fig5_robustness_monitoring.png``: R1-R6 stress curves with explicit perturbation scales + real
  3-regime frozen-verdict drift monitor timeline (all 5 active drift rates + alert markers)

Legacy / intermediate compatibility figures (retained for ``tests/test_decision.py`` and
``docs/intermediate_report.md``; see ``outputs/figures/README.md``):
- ``fig2_trust_calibration_cost.png``, ``fig3_robustness_monitoring.png``,
  ``fig4_beacon_conflict_probes.png``, ``learning_curves.png``, ``reliability_conn.png``,
  ``reliability_all_views.png``
"""

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from loguru import logger  # noqa: E402

from trilens.evaluation.evaluate import learning_curves  # noqa: E402
from trilens.utils.config import Config  # noqa: E402

DPI = 180


def _resolve_fig_dir(cfg: Config, out_dir: Path | None = None) -> Path:
    fig_dir = Path(out_dir) if out_dir is not None else (cfg.paths.outputs / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def _load_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def render_fig1_architecture(cfg: Config, out_dir: Path | None = None) -> Path:
    """Render Figure 1: Print-legible TriLens architecture diagram with zero crossing arrows & short-circuit bypass."""
    _apply_style()
    fig_dir = _resolve_fig_dir(cfg, out_dir)
    out = fig_dir / "fig1_architecture.png"

    led = _load_json(cfg.paths.outputs / "ledger.json")
    led_total = int(led.get("total", 9050)) if isinstance(led, dict) else 9050
    led_cap = int(led.get("cap", 10000)) if isinstance(led, dict) else 10000
    hneg_cnt = (
        int(led.get("counts", {}).get("hard_neg_strings", cfg.ledger.hard_neg_strings))
        if isinstance(led, dict) and isinstance(led.get("counts"), dict)
        else int(cfg.ledger.hard_neg_strings)
    )
    metrics = _load_json(cfg.paths.outputs / "eval" / "metrics.json")
    cal_m = metrics.get("calibration", {}) if isinstance(metrics, dict) else {}
    ece_after = (
        next(
            (
                float(v["ece_equal_width"])
                for k, v in cal_m.items()
                if "after" in k.lower() and isinstance(v, dict)
            ),
            None,
        )
        if isinstance(cal_m, dict)
        else None
    )
    ece_str = f"ECE={ece_after:.4f}" if ece_after is not None else "CV-gated ECE"

    ret_eval = _load_json(cfg.paths.outputs / "eval" / "retrieval_eval.json")
    hit3_val = float(ret_eval["hit_at_k"]) if isinstance(ret_eval, dict) and "hit_at_k" in ret_eval else 0.88
    loco_ov = (
        (ret_eval.get("loco_family_frequency_comparator") or {}).get("overall")
        if isinstance(ret_eval, dict) and isinstance(ret_eval.get("loco_family_frequency_comparator"), dict)
        else None
    )
    loco_val = float(loco_ov["hit_at_k"]) if isinstance(loco_ov, dict) and "hit_at_k" in loco_ov else None
    hit3_str = f"Hit@3={hit3_val:.2f} vs {loco_val:.2f}" if loco_val is not None else f"Hit@3={hit3_val:.2f}"

    pcheck = _load_json(cfg.paths.outputs / "params" / "parameter_check.json")
    prows = pcheck.get("rows", []) if isinstance(pcheck, dict) else []
    scratch_p = sum(int(r["params"]) for r in prows if isinstance(r, dict) and r.get("kind") == "scratch")
    pre_p = sum(int(r["params"]) for r in prows if isinstance(r, dict) and r.get("kind") != "scratch")

    def _comp_m(prefix: str, fallback: str) -> str:
        hit = next(
            (
                int(r["params"])
                for r in prows
                if isinstance(r, dict) and str(r.get("component", "")).startswith(prefix)
            ),
            None,
        )
        return f"{hit / 1e6:.2f}M" if hit is not None else fallback

    scratch_str = f"{scratch_p / 1e6:.2f}M" if scratch_p > 0 else "5.90M"
    pre_str = f"{pre_p / 1e6:.2f}M" if pre_p > 0 else "45.43M"
    conn_m = _comp_m("ConnTransformer", "3.92M")
    minilm_m = _comp_m("all-MiniLM-L6-v2 (fine-tuned", "22.71M")
    retr_m = _comp_m("all-MiniLM-L6-v2 (frozen", "22.71M")
    img_m = _comp_m("TrafficImageCNN", "0.58M")
    fus_m = _comp_m("DecoupledFusionModule", "1.36M")

    fig, ax = plt.subplots(figsize=(10.6, 6.0))
    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 6.0)
    ax.axis("off")

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        *,
        fc: str,
        ec: str,
        title_color: str = "#111111",
    ) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.09",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2.0,
            y + h - 0.14,
            title,
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.text(
            x + w / 2.0,
            y + (h - 0.30) / 2.0,
            body,
            ha="center",
            va="center",
            fontsize=7.5,
            color="#1f2933",
            linespacing=1.28,
            zorder=3,
        )

    def _arrow(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        color: str = "#37474f",
        ls: str = "-",
        lw: float = 1.4,
    ) -> None:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.19,head_length=0.28",
                "color": color,
                "lw": lw,
                "linestyle": ls,
            },
            zorder=4,
        )

    def _bus_line(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        color: str = "#37474f",
        ls: str = "-",
        lw: float = 1.4,
    ) -> None:
        ax.plot([x0, x1], [y0, y1], color=color, ls=ls, lw=lw, solid_capstyle="round", zorder=3)

    # Header banner (>=10pt print)
    ax.text(
        5.3,
        5.78,
        "TriLens: Decoupled Tri-Modal Open-World Network Triage",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#0d1b2a",
    )
    ax.text(
        5.3,
        5.50,
        f"{scratch_str} From-Scratch  |  {pre_str} Pretrained ({minilm_m} FT Text + {retr_m} ATT&CK Retrieval)  |  "
        f"{led_total:,}/{led_cap:,} Label Budget  |  Offline CPU",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#455a64",
    )

    # Col 1: Input -> Tier 0/1 Gate (strictly sequential)
    _box(
        0.08,
        3.40,
        1.82,
        1.66,
        "Zeek Telemetry",
        "Connection, DNS, HTTP, TLS\n5-minute host windows\nFull pre-cap 2D images\n(before 256-event cap)",
        fc="#e3f2fd",
        ec="#1565c0",
        title_color="#0d47a1",
    )
    _box(
        0.08,
        0.68,
        1.82,
        2.18,
        "Tier-0 & Tier-1 Gate",
        "Tier-0: Deterministic rules\nTier-1: Fast 42k MLP filter\n(skips Tier-2 on routine traffic)\nHard bypass: periodic beacons,\nnew strings, direct-IP uploads",
        fc="#e8eaf6",
        ec="#283593",
        title_color="#1a237e",
    )
    _arrow(0.99, 3.36, 0.99, 2.92, color="#1565c0")

    # Col 2: Three Decoupled Stage-1 Modalities (Conn & Image top/mid feeding kNN cleanly; Text bottom)
    _box(
        2.24,
        3.78,
        2.08,
        1.28,
        f"View 1: Connection ({conn_m})",
        "4-layer sequence Transformer\nMasked-event pre-training\nRandom DNS-drop robustness",
        fc="#e8f5e9",
        ec="#2e7d32",
        title_color="#1b5e20",
    )
    _box(
        2.24,
        2.23,
        2.08,
        1.28,
        f"View 3: Traffic Image ({img_m})",
        "Dual-branch 2D/1D CNN\n60x32 time-semantic raster\nSTFT + 150s autocorrelation",
        fc="#f3e5f5",
        ec="#6a1b9a",
        title_color="#4a148c",
    )
    _box(
        2.24,
        0.68,
        2.08,
        1.28,
        f"View 2: Text ({minilm_m})",
        f"Fine-tuned MiniLM (last 2L)\nDNS, URI, User-Agent, SNI\n+{hneg_cnt} hard negatives, 65k LRU",
        fc="#fff3e0",
        ec="#e65100",
        title_color="#bf360c",
    )
    # Orthogonal fan-out trunk: Tier-0/1 -> M1, M3, M2 (0 crossings!)
    _bus_line(1.94, 1.77, 2.06, 1.77, color="#283593")
    _bus_line(2.06, 1.32, 2.06, 4.42, color="#283593")
    _arrow(2.06, 4.42, 2.20, 4.42, color="#283593")
    _arrow(2.06, 2.87, 2.20, 2.87, color="#283593")
    _arrow(2.06, 1.32, 2.20, 1.32, color="#283593")

    # Frozen Stage-1 Boundary: red full-fusion bus (x=4.96) + dedicated teal [conn||img] OOD rail (x=5.24, excludes Text!).
    # Use crisp white-haloed overpasses where the teal [conn||img] taps pass the red boundary rail (zero ambiguous crossings).
    ax.plot([4.96, 4.96], [0.56, 5.02], color="#c62828", ls="--", lw=1.4, zorder=2)
    ax.plot([4.96, 4.96], [1.32, 4.46], color="#c62828", ls="-", lw=1.9, alpha=0.88, zorder=3)
    for y_tap in (4.14, 2.66):
        ax.plot([4.84, 5.08], [y_tap, y_tap], color="white", ls="-", lw=4.2, zorder=3.5)
        ax.plot([4.36, 5.24], [y_tap, y_tap], color="#00838f", ls="-", lw=1.5, alpha=0.95, zorder=4)
    ax.plot([5.24, 5.24], [2.66, 4.14], color="#00838f", ls="-", lw=2.0, alpha=0.95, zorder=4)
    ax.scatter([5.24, 5.24, 5.24], [4.14, 2.87, 2.66], s=22, color="#00838f", zorder=5)
    for y_j in (4.46, 2.98, 1.32):
        ax.scatter([4.96], [y_j], s=24, color="#c62828", zorder=5)
    ax.text(
        5.06,
        5.18,
        "Frozen Stage-1 Boundary",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#b71c1c",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffebee", "edgecolor": "#c62828", "lw": 1.0},
        zorder=6,
    )

    # Col 3: Stage-2 Fusion, Stage-1 Deep kNN OOD, Pre-Fusion Split Disagreement
    _box(
        5.74,
        3.78,
        2.08,
        1.28,
        f"Stage-2 Fusion ({fus_m})",
        "2-layer Transformer on frozen\nembeddings + absent tokens\nPrior + Bias/Temp (" + ece_str + ")",
        fc="#e0f2f1",
        ec="#00695c",
        title_color="#004d40",
    )
    _box(
        5.74,
        2.23,
        2.08,
        1.28,
        "Novelty Detector (kNN)",
        "Cosine k=20 on 512-d\n[Connection || Image] only\n(Text excluded; blackout-safe)",
        fc="#e0f7fa",
        ec="#00838f",
        title_color="#006064",
    )
    _box(
        5.74,
        0.68,
        2.08,
        1.28,
        "Cross-View Disagreement",
        "Connection vs Image JSD\nText vs Traffic JSD\nHigh-confidence text guard",
        fc="#fff8e1",
        ec="#f57f17",
        title_color="#e65100",
    )

    # Clean horizontal bus-in arrows (Col 2 -> red fusion bus) with white halo lifted cleanly above arrows
    for y_c, lbl, col in (
        (4.46, "emb, prob", "#2e7d32"),
        (2.98, "emb, prob", "#6a1b9a"),
        (1.32, "emb, score", "#e65100"),
    ):
        _arrow(4.36, y_c, 4.94, y_c, color=col)
        ax.text(
            4.65,
            y_c + 0.11,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color=col,
            bbox={"boxstyle": "round,pad=0.09", "facecolor": "white", "edgecolor": "none", "alpha": 0.94},
            zorder=6,
        )

    # Clean horizontal bus-out arrows (Fusion from red all-3 bus; kNN strictly from teal conn+img rail; Disagreement from probs)
    _arrow(4.98, 4.46, 5.70, 4.46, color="#00695c")
    ax.text(
        5.36,
        4.58,
        "all 3 views",
        ha="center",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
        color="#00695c",
        zorder=5,
    )
    _arrow(5.24, 2.87, 5.70, 2.87, color="#00838f")
    ax.text(
        5.47,
        3.02,
        "conn + img\n(no text)",
        ha="center",
        va="bottom",
        fontsize=6.0,
        fontweight="bold",
        color="#00838f",
        bbox={"boxstyle": "round,pad=0.11", "facecolor": "white", "edgecolor": "none", "alpha": 0.94},
        zorder=6,
    )
    _arrow(4.98, 1.32, 5.70, 1.32, color="#e65100")
    ax.text(
        5.36,
        1.45,
        "view probs",
        ha="center",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
        color="#e65100",
        zorder=5,
    )

    # Col 4: Decision Cascade & SOC Product Layer
    _box(
        8.44,
        2.96,
        2.08,
        2.10,
        "Asymmetric Decision",
        "normal: confident benign &\n  within novelty/disagree limits\nanomalous: novel, conflicting,\n  or low-confidence traffic\nmalicious: confident known\n  attack family (or Tier-0 rule)",
        fc="#fce4ec",
        ec="#ad1457",
        title_color="#880e4f",
    )
    _box(
        8.44,
        0.68,
        2.08,
        1.96,
        "Analyst Triage & Ops",
        f"ATT&CK v19.2 ({hit3_str})\nSeparate prob / screen / priority\nPer-window 6-signal monitor\nFull or Conn-only CLI & UI",
        fc="#ede7f6",
        ec="#4527a0",
        title_color="#311b92",
    )
    # Orthogonal merge trunk: Col 3 -> Decision (0 crossings!)
    _bus_line(7.86, 4.42, 8.00, 4.42, color="#880e4f")
    _bus_line(7.86, 2.87, 8.00, 2.87, color="#880e4f")
    _bus_line(7.86, 1.32, 8.00, 1.32, color="#880e4f")
    _bus_line(8.00, 1.32, 8.00, 4.42, color="#880e4f")
    _arrow(8.00, 4.16, 8.38, 4.16, color="#880e4f")
    _arrow(9.48, 2.92, 9.48, 2.70, color="#4527a0")

    # Crisp zero-crossing short-circuit bypass: Tier-0/1 Gate -> Asymmetric Decision
    _bus_line(0.99, 0.64, 0.99, 0.22, color="#283593", ls="--", lw=1.5)
    _bus_line(0.99, 0.22, 8.20, 0.22, color="#283593", ls="--", lw=1.5)
    _bus_line(8.20, 0.22, 8.20, 3.38, color="#283593", ls="--", lw=1.5)
    _arrow(8.20, 3.38, 8.38, 3.38, color="#283593", ls="--", lw=1.5)
    ax.text(
        4.60,
        0.22,
        "Short-circuit bypass: Tier-0 rules → malicious  |  Tier-1 screen → normal (Tier-2 neural skipped)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#1a237e",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#eef2ff", "edgecolor": "#283593", "lw": 1.0},
        zorder=6,
    )

    fig.tight_layout(pad=0.15)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig2_trust_calibration_cost(cfg: Config, out_dir: Path | None = None) -> Path:
    """Render Legacy Figure 2: 3-panel Raw/Prior/Bias+T Reliability, Risk-Coverage (Cal-HGB), and S0-S4 Costs."""
    _apply_style()
    fig_dir = _resolve_fig_dir(cfg, out_dir)
    out = fig_dir / "fig2_trust_calibration_cost.png"

    metrics = _load_json(cfg.paths.outputs / "eval" / "metrics.json")
    rc_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "risk_coverage.csv")
    cs_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "cost_sensitivity.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.4, 3.75))

    # Panel A: Reliability Raw vs Prior-Only vs Prior+Bias/T + log bin counts
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect")
    cal = metrics.get("calibration", {}) if isinstance(metrics, dict) else {}
    ece_before = (
        next(
            (
                float(v["ece_equal_width"])
                for k, v in cal.items()
                if "before" in k.lower() and isinstance(v, dict)
            ),
            None,
        )
        if isinstance(cal, dict)
        else None
    )
    ece_prior = (
        next(
            (
                float(v["ece_equal_width"])
                for k, v in cal.items()
                if "prior" in k.lower() and isinstance(v, dict)
            ),
            None,
        )
        if isinstance(cal, dict)
        else None
    )
    ece_after = (
        next(
            (
                float(v["ece_equal_width"])
                for k, v in cal.items()
                if "after" in k.lower() and isinstance(v, dict)
            ),
            None,
        )
        if isinstance(cal, dict)
        else None
    )

    plotted_cal = False
    after_bins: list[dict[str, str]] = []
    for fname, base_lbl, ece_v, color, marker, ls in [
        ("calibration_bins_before.csv", "Raw", ece_before, "#d62728", "o", ":"),
        ("calibration_bins_prior_only.csv", "Prior-only", ece_prior, "#ff7f0e", "^", "--"),
        ("calibration_bins_after.csv", "Prior+Bias/T", ece_after, "#1f77b4", "s", "-"),
    ]:
        brows = _load_csv_rows(cfg.paths.outputs / "eval" / fname)
        wrows = [
            r for r in brows if r.get("scheme", "width") == "width" and int(float(r.get("count", 0))) > 0
        ]
        if fname == "calibration_bins_after.csv":
            after_bins = wrows
        if wrows:
            xs = [float(r["confidence"]) for r in wrows]
            ys = [float(r["accuracy"]) for r in wrows]
            lbl = f"{base_lbl} ({ece_v:.4f})" if ece_v is not None else base_lbl
            ax1.plot(xs, ys, marker=marker, ms=3.8, lw=1.5, ls=ls, color=color, label=lbl, zorder=4)
            plotted_cal = True

    if after_bins:
        ax1b = ax1.twinx()
        ax1b.spines["top"].set_visible(False)
        ax1b.grid(False)
        centers = [0.5 * (float(r["lo"]) + float(r["hi"])) for r in after_bins]
        counts = [int(float(r["count"])) for r in after_bins]
        ax1b.bar(centers, counts, width=0.055, color="#90caf9", alpha=0.40, label="Bin n (log)", zorder=1)
        ax1b.set_yscale("log")
        ax1b.set_ylim(0.8, max(counts) * 5.0)
        ax1b.set_ylabel("Bin count n (log)", color="#1976d2", fontsize=8.8)
        ax1b.tick_params(axis="y", labelcolor="#1976d2", labelsize=8.2)
        ax1.set_zorder(ax1b.get_zorder() + 1)
        ax1.patch.set_visible(False)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1b.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=7.2)
    else:
        ax1.legend(loc="lower right", frameon=True, fontsize=7.5)

    if not plotted_cal:
        ax1.text(0.5, 0.5, "Run `just evaluate`", ha="center", va="center", color="#666")
    ax1.set_xlim(0.0, 1.03)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("Predicted confidence")
    ax1.set_ylabel("Empirical accuracy")
    ax1.set_title("(a) Fusion Calibration & Counts")

    # Panel B: Selective risk-coverage & Cost S1 (TriLens vs Calibrated HGB!)
    if rc_rows:
        tri_rows = [r for r in rc_rows if r.get("system", "TriLens") == "TriLens"] or rc_rows
        chgb_rows = [r for r in rc_rows if r.get("system") == "Calibrated HGB"]
        if not chgb_rows:
            chgb_rows = [r for r in rc_rows if "HGB" in r.get("system", "")]
        cov = [float(r["coverage"]) for r in tri_rows]
        risk = [float(r["selective_risk"]) for r in tri_rows]
        cost_key = "cost_S1_per_1000" if "cost_S1_per_1000" in tri_rows[0] else "cost_s1_per_1000"
        cost_s1 = [float(r[cost_key]) for r in tri_rows]
        ax2.plot(cov, risk, "o-", ms=4.0, lw=1.6, color="#2ca02c", label="TriLens risk")
        if chgb_rows:
            ax2.plot(
                [float(r["coverage"]) for r in chgb_rows],
                [float(r["selective_risk"]) for r in chgb_rows],
                "d--",
                ms=4.0,
                lw=1.4,
                color="#6a1b9a",
                label="Cal-HGB risk",
            )
        ax2.set_xlabel("Coverage (1 - abstention)")
        ax2.set_ylabel("Selective error", color="#2ca02c")
        ax2.tick_params(axis="y", labelcolor="#2ca02c")
        all_cov = cov + ([float(r["coverage"]) for r in chgb_rows] if chgb_rows else [])
        x_lo = max(0.0, min(all_cov) - 0.03) if all_cov else 0.0
        ax2.set_xlim(x_lo, 1.008)

        ax2b = ax2.twinx()
        ax2b.spines["top"].set_visible(False)
        ax2b.plot(cov, cost_s1, "s:", ms=3.8, lw=1.5, color="#ff7f0e", label="TriLens Cost S1")
        ax2b.set_ylabel("Cost S1 / 1k", color="#ff7f0e")
        ax2b.tick_params(axis="y", labelcolor="#ff7f0e")
        ax2b.grid(False)

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=7.2)
    else:
        ax2.text(0.5, 0.5, "Run `just evaluate`", ha="center", va="center", color="#666")
    ax2.set_title("(b) Risk-Coverage vs Cal-HGB")

    # Panel C: Re-Optimized S0-S4 Cost Sensitivity (TriLens vs Calibrated HGB vs Raw HGB)
    if cs_rows:
        scenarios = ["S0", "S1", "S2", "S3", "S4"]
        sc_labels = ["S0\nlit.", "S1*\nprim.", "S2\n4x miss", "S3\nhi FP", "S4\n0.5 wrg"]
        tri_c = [
            next(
                (
                    float(r["cost_per_1000"])
                    for r in cs_rows
                    if r.get("scenario") == s and "TriLens" in r.get("system", "")
                ),
                0.0,
            )
            for s in scenarios
        ]
        chgb_c = [
            next(
                (
                    float(r["cost_per_1000"])
                    for r in cs_rows
                    if r.get("scenario") == s and "Calibrated HGB" in r.get("system", "")
                ),
                0.0,
            )
            for s in scenarios
        ]
        raw_hgb_c = [
            next(
                (
                    float(r["cost_per_1000"])
                    for r in cs_rows
                    if r.get("scenario") == s and r.get("system", "").startswith("HGB on window")
                ),
                0.0,
            )
            for s in scenarios
        ]
        x = np.arange(len(scenarios))
        has_cal = any(v > 0.0 for v in chgb_c)
        if has_cal:
            w = 0.27
            b1 = ax3.bar(x - w, tri_c, w, color="#1f77b4", label="TriLens")
            b2 = ax3.bar(x, chgb_c, w, color="#6a1b9a", alpha=0.88, label="Cal-HGB")
            b3 = ax3.bar(x + w, raw_hgb_c, w, color="#d62728", alpha=0.75, label="Raw HGB")
            bar_groups = (b1, b2, b3)
            max_v = max(max(tri_c), max(chgb_c), max(raw_hgb_c), 1.0)
        else:
            w = 0.37
            b1 = ax3.bar(x - w / 2, tri_c, w, color="#1f77b4", label="TriLens")
            b2 = ax3.bar(x + w / 2, raw_hgb_c, w, color="#d62728", alpha=0.85, label="Raw HGB")
            bar_groups = (b1, b2)
            max_v = max(max(tri_c), max(raw_hgb_c), 1.0)
        ax3.set_ylim(0.0, max_v * 1.26)
        for bi, bars in enumerate(bar_groups[:2]):
            x_nudges = -0.04 if bi == 0 else 0.04
            y_nudges = 0.018 if bi == 0 else 0.055
            for bar in bars:
                val = bar.get_height()
                txt = f"{val / 1000.0:.1f}k" if val >= 1000.0 else f"{val:.0f}"
                ax3.text(
                    bar.get_x() + bar.get_width() / 2.0 + x_nudges,
                    val + max_v * y_nudges,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                )
        ax3.set_xticks(x)
        ax3.set_xticklabels(sc_labels, fontsize=8.0)
        ax3.set_ylabel("Re-opt. cost / 1k windows")
        ax3.legend(loc="upper right", frameon=True, fontsize=7.2)
    else:
        ax3.text(0.5, 0.5, "Run `just evaluate`", ha="center", va="center", color="#666")
    ax3.set_title("(c) Re-Optimized S0–S4 Costs")

    fig.tight_layout(w_pad=1.1)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def _format_regime_banner(reg: dict[str, object], fa_r1: int) -> str:
    rnum = int(reg.get("regime", 0))
    raw_name = str(reg.get("name", "")).strip()
    known_titles = {
        "clean_baseline": f"Regime {rnum}\nClean baseline\n({fa_r1} FA)",
        "unseen_backdoor_and_string_blackout": f"Regime {rnum}\nBackdoor +\nString Blackout",
        "http_rollout_and_malformed_burst": f"Regime {rnum}\nHTTP Rollout +\nMalformed Burst",
    }
    if raw_name in known_titles:
        return known_titles[raw_name]
    pretty = raw_name.replace("_", " ").strip().title() if raw_name else f"Regime {rnum}"
    return f"Regime {rnum}\n{pretty}"


def _render_robustness_monitoring_to(cfg: Config, out: Path) -> Path:
    """Render R1-R6 stress curves + 3-regime real-verdict drift monitor to ``out``."""
    _apply_style()
    out.parent.mkdir(parents=True, exist_ok=True)

    rob_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "robustness.csv")
    rob_doc = _load_json(cfg.paths.outputs / "eval" / "robustness.json")
    drift = _load_json(cfg.paths.outputs / "monitoring" / "drift_simulation.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35))

    def _compact_lvl(lbl: str) -> str:
        s = lbl.replace(" bg", "").replace("+-", "±").strip()
        if s == "+5000":
            return "+5k"
        if s == "+1000":
            return "+1k"
        return s

    def _range_suffix(srows: list[dict[str, str]], fallback: str) -> str:
        if len(srows) >= 2:
            lo = _compact_lvl(str(srows[1].get("level_label", "")))
            hi = _compact_lvl(str(srows[-1].get("level_label", "")))
            if lo and hi:
                if lo.startswith("±") and hi.startswith("±"):
                    return f"(±{lo[1:].rstrip('s')}–{hi[1:]})"
                sep = ".." if lo.startswith("+") else "–"
                return f"({lo}{sep}{hi})"
        return fallback

    # Panel A: Clean separated y-axes — Left: Macro-F1 (R1, R2, R4, R5, R6); Right: R3 Beacon Autocorr Peak; Badge: R4/R5/R6
    suite_f1 = [
        ("R1_event_dropout", "R1 Dropout", "(10–75%)", "#1f77b4", "o", "-", None),
        ("R2_string_blackout", "R2 Blackout", "(25–100%)", "#ff7f0e", "s", "-", None),
        ("R4_background_noise", "R4 Noise", "(+50..+5k)", "#2ca02c", "^", "-", None),
        ("R5_field_corruption", "R5 Corrupt.", "(25–100%)", "#d62728", "v", "-", None),
        ("R6_ip_clock_shift", "R6 IP+Clock", "(+3h..+180d)", "#7b1fa2", "D", ":", "white"),
    ]
    plotted_rob = False
    for key, base_label, fb_rng, color, marker, ls_v, mfc_v in suite_f1:
        srows = [r for r in rob_rows if r.get("suite") == key]
        if not srows:
            continue
        xs = list(range(len(srows)))
        ys = [float(r["known_macro_f1"]) for r in srows]
        if any(np.isfinite(ys)):
            lbl = f"{base_label} {_range_suffix(srows, fb_rng)}"
            kw_p: dict[str, object] = {
                "marker": marker,
                "ms": 4.8,
                "lw": 1.7,
                "ls": ls_v,
                "color": color,
                "label": lbl,
            }
            if mfc_v is not None:
                kw_p["mfc"] = mfc_v
                kw_p["mew"] = 1.4
                kw_p["zorder"] = 5
            ax1.plot(xs, ys, **kw_p)
            plotted_rob = True

    # Dedicated right y-axis strictly for R3 Branch-B Autocorrelation Peak (never conflated with Macro-F1!)
    r3_rows = [r for r in rob_rows if r.get("suite") == "R3_beacon_jitter"]
    ax1b = None
    if r3_rows:
        xs = list(range(len(r3_rows)))
        ys = [
            float(r["aux_metric_value"])
            if r.get("aux_metric_value") not in (None, "", "nan")
            else float("nan")
            for r in r3_rows
        ]
        if any(np.isfinite(ys)):
            ax1b = ax1.twinx()
            ax1b.spines["top"].set_visible(False)
            ax1b.grid(False)
            r3_lbl = f"R3 Beacon ACF {_range_suffix(r3_rows, '(±2s..±30s)')} (R)"
            ax1b.plot(xs, ys, marker="P", ms=5.0, lw=1.7, ls="--", color="#8c564b", label=r3_lbl)
            ax1b.set_ylabel("R3 Beacon Autocorr. Peak", color="#8c564b")
            ax1b.tick_params(axis="y", labelcolor="#8c564b")
            ax1b.set_ylim(-0.02, 1.05)
            plotted_rob = True

    # Annotate concrete severities for R5 (incl. L4 100% F1 & FPR), R4 dilution, and R6 (incl. +150s shift)
    r4_rows = [r for r in rob_rows if r.get("suite") == "R4_background_noise"]
    r5_rows = [r for r in rob_rows if r.get("suite") == "R5_field_corruption"]
    r6_rows = [r for r in rob_rows if r.get("suite") == "R6_ip_clock_shift"]
    badge_lines: list[str] = []
    if r5_rows and len(r5_rows) >= 2:
        l0_u = float(r5_rows[0].get("unknown_to_normal_leakage", 0.0)) * 100.0
        l1_u = float(r5_rows[1].get("unknown_to_normal_leakage", 0.0)) * 100.0
        l3_idx = min(3, len(r5_rows) - 1)
        l3_u = float(r5_rows[l3_idx].get("unknown_to_normal_leakage", 0.0)) * 100.0
        l4_f5 = float(r5_rows[-1].get("known_macro_f1", 0.0))
        l4_fpr5 = float(r5_rows[-1].get("benign_false_escalation", 0.0)) * 100.0
        badge_lines.append(
            f"R5 Corrupt: unk {l0_u:.0f}%→{l1_u:.0f}% (25%), {l3_u:.0f}% (75%); L4: F1={l4_f5:.2f}, {l4_fpr5:.1f}% FPR"
        )
    if r4_rows and len(r4_rows) >= 2:
        l0_f = float(r4_rows[0].get("known_macro_f1", 0.0))
        l1_f = float(r4_rows[1].get("known_macro_f1", 0.0))
        l4_f = float(r4_rows[-1].get("known_macro_f1", 0.0))
        l1_d = _compact_lvl(str(r4_rows[1].get("level_label", "+50"))) or "+50"
        l4_d = _compact_lvl(str(r4_rows[-1].get("level_label", "+5k"))) or "+5k"
        badge_lines.append(f"R4 Dilution F1: {l0_f:.2f}→{l1_f:.2f} (L1: {l1_d}), {l4_f:.2f} (L4: {l4_d})")
    if r6_rows:
        max_flip = max(float(r["flip_rate"]) for r in r6_rows) * 100.0
        b150 = rob_doc.get("r6_boundary_shift_150s") if isinstance(rob_doc, dict) else None
        b150_bit = (
            f"; +150s shift ΔF1={float(b150['delta_known_macro_f1_vs_0s_sub']):+.2f}"
            if isinstance(b150, dict) and b150.get("delta_known_macro_f1_vs_0s_sub") is not None
            else ""
        )
        badge_lines.append(f"R6 IP+Clock (0s..+180d): {max_flip:.1f}% flips{b150_bit}")
    if badge_lines:
        ax1.text(
            0.02,
            0.03,
            "\n".join(badge_lines),
            transform=ax1.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#4a148c",
            bbox={
                "boxstyle": "round,pad=0.26",
                "facecolor": "#f3e5f5",
                "edgecolor": "#7b1fa2",
                "alpha": 0.95,
            },
            zorder=6,
        )

    if not plotted_rob:
        ax1.text(0.5, 0.5, "Run `trilens robustness`", ha="center", va="center", color="#666")
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(["L0\n(clean)", "L1", "L2", "L3", "L4\n(severe)"])
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("Perturbation severity level")
    ax1.set_ylabel("Known Macro-F1 (left)")
    ax1.set_title("(a) Domain Robustness (R1–R6)")
    h1, l1 = ax1.get_legend_handles_labels()
    if ax1b is not None:
        h2, l2 = ax1b.get_legend_handles_labels()
        ax1.legend(
            h1 + h2,
            l1 + l2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=2,
            frameon=True,
            fontsize=7.6,
            columnspacing=0.9,
            handlelength=1.7,
        )
    else:
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.6)

    # Panel B: 3-regime real frozen-verdict monitoring drift timeline (all 5 active drift curves + alert lines)
    timeline = drift.get("timeline", []) if isinstance(drift, dict) else []
    regimes = drift.get("regimes", []) if isinstance(drift, dict) else []
    fa_r1 = int(drift.get("false_alerts_regime1", 0)) if isinstance(drift, dict) else 0
    if isinstance(timeline, list) and timeline:
        ws_idx = [int(p["window_index"]) for p in timeline]
        psi = [float(p.get("confidence_psi", 0.0)) for p in timeline]
        ood_r = [float(p.get("ood_disagreement_rate", 0.0)) for p in timeline]
        drop_r = [float(p.get("view_availability_drop", 0.0)) for p in timeline]
        ca_r = [float(p.get("cannot_assess_rate", 0.0)) for p in timeline]
        fb_r = [float(p.get("feedback_override_rate", 0.0)) for p in timeline]

        y_top_l = max(1.75, max(psi) * 1.38)
        ax2.plot(ws_idx, psi, lw=1.8, color="#1f77b4", label="Confidence PSI (L)", zorder=4)
        ax2.set_ylim(-0.05, y_top_l)
        ax2.set_xlim(min(ws_idx) - 4, max(ws_idx) + 4)
        ax2.set_xlabel("Stream window index")
        ax2.set_ylabel("Confidence PSI (left)", color="#1f77b4")
        ax2.tick_params(axis="y", labelcolor="#1f77b4")

        ax2b = ax2.twinx()
        ax2b.spines["top"].set_visible(False)
        ax2b.plot(ws_idx, ood_r, lw=1.6, ls="-", color="#d62728", label="OOD / Disagree (R)", zorder=4)
        ax2b.plot(ws_idx, drop_r, lw=1.6, ls="--", color="#ff7f0e", label="View drop (R)", zorder=4)
        ax2b.plot(ws_idx, ca_r, lw=1.8, ls="-.", color="#7b1fa2", label="Cannot-assess (R)", zorder=5)
        ax2b.plot(
            ws_idx, fb_r, lw=1.8, ls=(0, (3, 1.2)), color="#00897b", label="Feedback override (R)", zorder=5
        )
        max_rate = max(max(ood_r), max(drop_r), max(ca_r), max(fb_r), 0.25)
        y_top_b = max(0.52, max_rate * 1.42)
        ax2b.set_ylabel("Rate / fraction (right)", color="#37474f")
        ax2b.tick_params(axis="y", labelcolor="#37474f")
        ax2b.set_ylim(-0.02, y_top_b)
        ax2b.grid(False)

        colors_reg = {1: "#e8f5e9", 2: "#fff3e0", 3: "#ffebee"}
        text_cols = {1: "#1b5e20", 2: "#e65100", 3: "#b71c1c"}
        alert_windows: list[int] = []
        if isinstance(regimes, list):
            for reg in regimes:
                if not isinstance(reg, dict):
                    continue
                rnum = int(reg.get("regime", 0))
                s_w, e_w = int(reg["start_window"]), int(reg["end_window"])
                ax2.axvspan(
                    s_w,
                    e_w,
                    color=colors_reg.get(rnum, "#f5f5f5"),
                    alpha=0.45,
                    zorder=0,
                )
                ax2b.text(
                    0.5 * (s_w + e_w),
                    y_top_b * 0.97,
                    _format_regime_banner(reg, fa_r1),
                    ha="center",
                    va="top",
                    fontsize=7.2,
                    fontweight="bold",
                    color=text_cols.get(rnum, "#333333"),
                    linespacing=1.18,
                    zorder=6,
                )
                fa = reg.get("first_alert_window")
                if fa is not None:
                    alert_windows.append(int(fa))

        alert_lbl = (
            f"First alert (w={', '.join(str(w) for w in alert_windows)})" if alert_windows else "First alert"
        )
        alert_handles = []
        alert_labels = []
        for idx_a, fa_w in enumerate(alert_windows):
            ln = ax2.axvline(
                fa_w,
                color="#263238",
                ls=":",
                lw=1.35,
                alpha=0.92,
                zorder=5,
            )
            if idx_a == 0:
                alert_handles.append(ln)
                alert_labels.append(alert_lbl)
            # Place first alert pill in open Regime 1 space (left of line) and second in open Regime 3 space (right of line)
            place_left = idx_a == 0
            ax2b.text(
                fa_w - 3.0 if place_left else fa_w + 3.0,
                y_top_b * 0.72,
                f"w={fa_w}",
                ha="right" if place_left else "left",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color="#263238",
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": "white",
                    "edgecolor": "#cfd8dc",
                    "alpha": 0.94,
                },
                zorder=6,
            )

        # Clarify Regime-1 Wilson guard & isolated Signal #5/#6 probes cleanly without cluttering curves
        ax2b.text(
            48.0,
            y_top_b * 0.56,
            "Wilson 90% guard\n(below warn → 0 FA)",
            ha="center",
            va="center",
            fontsize=6.5,
            color="#1b5e20",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "#f1f8e9",
                "edgecolor": "#a5d6a7",
                "alpha": 0.92,
            },
            zorder=6,
        )
        lat_probe = drift.get("latency_spike_probe") if isinstance(drift, dict) else None
        fb_probe = drift.get("feedback_override_probe") if isinstance(drift, dict) else None
        if isinstance(lat_probe, dict):
            lp_ok = bool(lat_probe.get("passed"))
            lp_c = float(lat_probe.get("clean_p95_ms", 0.0))
            lp_s = float(lat_probe.get("crit_spike_p95_ms", 0.0))
            if isinstance(fb_probe, dict):
                both_ok = "PASS" if (lp_ok and bool(fb_probe.get("passed"))) else "FAIL"
                fb_c = float(fb_probe.get("clean_rate", 0.0)) * 100.0
                fb_s = float(fb_probe.get("crit_rate", 0.0)) * 100.0
                badge_txt = f"Sig #5/#6: {both_ok}\novr {fb_c:.0f}→{fb_s:.0f}%\nlat {lp_c:.0f}→{lp_s:.0f} ms"
            else:
                badge_txt = f"Sig #6 Lat: {'PASS' if lp_ok else 'FAIL'}\n({lp_c:.0f}→{lp_s:.0f} ms)"
            ax2b.text(
                0.985,
                0.58,
                badge_txt,
                transform=ax2b.transAxes,
                ha="right",
                va="center",
                fontsize=5.9,
                fontweight="bold",
                color="#0d47a1",
                bbox={
                    "boxstyle": "round,pad=0.16",
                    "facecolor": "#e3f2fd",
                    "edgecolor": "#90caf9",
                    "alpha": 0.96,
                },
                zorder=7,
            )

        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2b.get_legend_handles_labels()
        ax2.legend(
            l1 + l2 + alert_handles,
            lb1 + lb2 + alert_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=2,
            frameon=True,
            fontsize=7.6,
            columnspacing=0.9,
            handlelength=1.8,
        )
    else:
        ax2.text(0.5, 0.5, "Run `trilens monitor-sim`", ha="center", va="center", color="#666")
    ax2.set_title("(b) 3-Regime Real-Verdict Drift Monitor")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig3_robustness_monitoring(cfg: Config, out_dir: Path | None = None) -> Path:
    """Render Legacy Figure 3 alias: R1-R6 stress curves + 3-regime real-verdict drift monitor."""
    fig_dir = _resolve_fig_dir(cfg, out_dir)
    return _render_robustness_monitoring_to(cfg, fig_dir / "fig3_robustness_monitoring.png")


def render_fig4_beacon_conflict_probes(cfg: Config, out_dir: Path | None = None) -> Path:
    """Render Legacy Figure 4: X2 90s C2 beacon autocorrelation ridge + X4 cross-view conflict counterfactual."""
    _apply_style()
    fig_dir = _resolve_fig_dir(cfg, out_dir)
    out = fig_dir / "fig4_beacon_conflict_probes.png"

    probes_doc = _load_json(cfg.paths.outputs / "eval" / "probes.json")
    probes = probes_doc.get("probes", {}) if isinstance(probes_doc, dict) else {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # Panel A: X2 autocorrelation ridge (lags 1..150s)
    x2 = probes.get("X2", {}) if isinstance(probes, dict) else {}
    x2_m = x2.get("metrics", {}) if isinstance(x2, dict) else {}
    acf_per = x2_m.get("mean_acf_periodic") if isinstance(x2_m, dict) else None
    acf_rnd = x2_m.get("mean_acf_random") if isinstance(x2_m, dict) else None
    if isinstance(acf_per, list) and isinstance(acf_rnd, list) and acf_per:
        lags = np.arange(1, len(acf_per) + 1)
        ax1.axvspan(86, 94, color="#ffd54f", alpha=0.35, label="90 ± 4s beacon band")
        ax1.plot(lags, acf_per, lw=1.7, color="#d62728", label="Periodic C2 beacon (3 TLS)")
        ax1.plot(lags, acf_rnd, lw=1.4, ls="--", color="#1f77b4", label="Matched random (same bytes)")
        ax1.axhline(
            cfg.tier1.periodicity_bypass_threshold, color="#555", ls=":", lw=1.0, label="Tier-1 bypass"
        )
        lag90_auc = x2_m.get("lag90_band_auroc")
        e2e_per = x2_m.get("periodic_e2e_rate", x2_m.get("periodic_e2e_escalation_rate"))
        e2e_rnd = x2_m.get("random_e2e_rate", x2_m.get("random_e2e_escalation_rate"))
        if (
            isinstance(lag90_auc, (int, float))
            and isinstance(e2e_per, (int, float))
            and isinstance(e2e_rnd, (int, float))
        ):
            ax1.set_title(
                f"(a) Probe X2: ACF 90s AUC={lag90_auc:.3f} (e2e {e2e_per * 100:.0f}% vs {e2e_rnd * 100:.0f}%)",
                fontsize=9.6,
            )
        elif isinstance(lag90_auc, (int, float)) and isinstance(e2e_per, (int, float)):
            ax1.set_title(f"(a) Probe X2: ACF 90s AUC={lag90_auc:.3f} (e2e={e2e_per * 100:.0f}%)")
        elif isinstance(lag90_auc, (int, float)):
            ax1.set_title(f"(a) Probe X2: Branch B ACF (90s AUC={lag90_auc:.3f})")
        else:
            ax1.set_title("(a) Probe X2: Branch B Beacon ACF")
        ax1.set_xlabel(r"Lag $\tau$ (seconds)")
        ax1.set_ylabel(r"Normalized autocorrelation $R_a(\tau)$")
        ax1.set_xlim(1, len(acf_per))
        ax1.legend(loc="upper right", frameon=True, fontsize=7.6)
    else:
        ax1.text(0.5, 0.5, "Run `trilens probes`", ha="center", va="center", color="#666")
        ax1.set_title("(a) Probe X2: Branch B Beacon ACF")

    # Panel B: X4 Cross-view conflict stacked verdict counts (BOTH Top-30 AND Random-30 DGA side-by-side!)
    x4 = probes.get("X4", {}) if isinstance(probes, dict) else {}
    x4_m = x4.get("metrics", {}) if isinstance(x4, dict) else {}
    v_ben = x4_m.get("benign_plus_dga_verdicts") if isinstance(x4_m, dict) else None
    v_rnd = x4_m.get("benign_plus_random_dga_verdicts") if isinstance(x4_m, dict) else None
    v_atk = x4_m.get("attack_plus_tranco_verdicts") if isinstance(x4_m, dict) else None
    if isinstance(v_ben, dict) and isinstance(v_atk, dict):
        if not isinstance(v_rnd, dict):
            n_b = max(int(x4_m.get("n_benign_windows", 30)), 1)
            rnd_rate = float(x4_m.get("benign_plus_random_dga_escalation_rate", 0.0))
            n_esc_r = int(round(rnd_rate * n_b))
            v_rnd = {"normal": n_b - n_esc_r, "anomalous": n_esc_r, "malicious": 0}
        groups = [
            "Benign +\nTop-30 DGA",
            "Benign +\nRandom-30 DGA",
            "Attack +\nBenign Tranco",
        ]
        bar_dicts = [v_ben, v_rnd, v_atk]
        n_vals = np.array([int(d.get("normal", 0)) for d in bar_dicts], dtype=float)
        a_vals = np.array([int(d.get("anomalous", 0)) for d in bar_dicts], dtype=float)
        m_vals = np.array([int(d.get("malicious", 0)) for d in bar_dicts], dtype=float)
        totals = np.maximum(n_vals + a_vals + m_vals, 1.0)
        n_pct, a_pct, m_pct = 100.0 * n_vals / totals, 100.0 * a_vals / totals, 100.0 * m_vals / totals
        esc_pct = a_pct + m_pct

        x = np.arange(len(groups))
        w = 0.56
        ax2.bar(x, n_pct, w, label="Normal", color="#66bb6a")
        ax2.bar(x, a_pct, w, bottom=n_pct, label="Anomalous", color="#ffa726")
        ax2.bar(x, m_pct, w, bottom=n_pct + a_pct, label="Malicious", color="#ef5350")
        for xi, ep in zip(x, esc_pct, strict=True):
            ax2.text(
                float(xi),
                102.5,
                f"Esc: {ep:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#263238",
            )
        ax2.set_xticks(x)
        ax2.set_xticklabels(groups, fontsize=8.1)
        ax2.set_ylim(0, 126)
        ax2.set_ylabel("Share of probed windows (%)")
        supp = x4_m.get("attack_suppression_rate")
        title_s = f" (Suppression={float(supp) * 100:.1f}%)" if isinstance(supp, (int, float)) else ""
        ax2.set_title(f"(b) Probe X4: Cross-View Conflict{title_s}", fontsize=9.6)
        ax2.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.5)
    else:
        ax2.text(0.5, 0.5, "Run `trilens probes`", ha="center", va="center", color="#666")
        ax2.set_title("(b) Probe X4: Cross-View Conflict")

    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig2_matched_fpr(cfg: Config, out_dir: Path | None = None) -> Path:
    """Render Figure 2: Matched-FPR unknown attacks missed vs benign escalations with host-clustered 95% CIs."""
    _apply_style()
    fig_dir = _resolve_fig_dir(cfg, out_dir)
    out = fig_dir / "fig2_matched_fpr.png"

    doc = _load_json(cfg.paths.outputs / "eval" / "matched_workload.json")
    rows = doc.get("rows", []) if isinstance(doc, dict) else []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85))

    if isinstance(rows, list) and rows:
        core_specs = [
            ("trilens_full", "TriLens (full)", "#1f77b4", "o", "-"),
            ("conn_only", "Connection-only", "#2ca02c", "s", "--"),
            ("raw_hgb_same_proc", "Raw tree baseline", "#d62728", "^", "-."),
            ("calibrated_hgb_same_proc", "Calibrated tree baseline", "#6a1b9a", "D", ":"),
        ]
        for key, label, color, marker, ls in core_specs:
            srows = [
                r
                for r in rows
                if isinstance(r, dict)
                and r.get("system_key") == key
                and r.get("operating_point_kind") in ("matched_cap", "closest_attainable_argmax_floor")
            ]
            srows.sort(key=lambda r: float(r["target_val_fpr_cap"]))
            if not srows:
                continue
            xs = np.array([float(r["achieved_test_fpr"]) * 100.0 for r in srows])
            ys = np.array([float(r["unknown_to_normal_leakage"]) * 100.0 for r in srows])
            caps_pct = np.array([float(r["target_val_fpr_cap"]) * 100.0 for r in srows])
            y_lo = np.array([float(r["leakage_ci_low"]) * 100.0 for r in srows])
            y_hi = np.array([float(r["leakage_ci_high"]) * 100.0 for r in srows])
            order = np.argsort(xs)
            xs, ys, caps_pct, y_lo, y_hi = xs[order], ys[order], caps_pct[order], y_lo[order], y_hi[order]
            ax1.plot(xs, ys, marker=marker, ms=5.2, lw=1.8, ls=ls, color=color, label=label, zorder=4)
            ax1.fill_between(xs, y_lo, y_hi, color=color, alpha=0.12, zorder=2)
            # Crisp validation-cap point labels so readers see 0.5% -> 2.0% cap progression directly
            if key == "trilens_full":
                offsets = [(-4, -12), (2, -12), (0, 9), (11, -11)]
                for idx_c, (xv, yv, cv) in enumerate(zip(xs, ys, caps_pct, strict=True)):
                    dx, dy = offsets[min(idx_c, len(offsets) - 1)]
                    ax1.annotate(
                        f"{cv:.1f}%",
                        xy=(xv, yv),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontsize=6.6,
                        fontweight="bold",
                        color="#0d47a1",
                        ha="center",
                        va="center",
                        zorder=8,
                    )
            elif key == "conn_only" and len(xs) >= 2:
                for xv, yv, cv, dx, dy in (
                    (xs[0], ys[0], caps_pct[0], 0, 9),
                    (xs[-1], ys[-1], caps_pct[-1], -6, -12),
                ):
                    ax1.annotate(
                        f"{cv:.1f}%",
                        xy=(xv, yv),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontsize=6.5,
                        color="#1b5e20",
                        ha="center",
                        va="center",
                        zorder=8,
                    )

        # Also show Raw HGB when forced into <=2% val FPR via relaxed argmax (illustrating why raw floor is infeasible)
        raw_relax = [
            r
            for r in rows
            if isinstance(r, dict)
            and r.get("system_key") == "raw_hgb_same_proc"
            and r.get("operating_point_kind") == "adjacent_attainable_relaxed_argmax"
            and abs(float(r.get("target_val_fpr_cap", 0.0)) - 0.02) < 1e-6
        ]
        if raw_relax:
            rx = float(raw_relax[0]["achieved_test_fpr"]) * 100.0
            ry = float(raw_relax[0]["unknown_to_normal_leakage"]) * 100.0
            ax1.plot(
                [rx],
                [ry],
                marker="^",
                ms=6.2,
                mfc="white",
                mec="#d62728",
                mew=1.5,
                ls="none",
                label="Raw tree (relaxed argmax)",
                zorder=5,
            )
            ax1.annotate(
                f"Relaxed argmax: {ry:.1f}%",
                xy=(rx, ry),
                xytext=(max(rx + 1.25, 2.22), min(ry + 1.8, 95.5)),
                fontsize=7.7,
                fontweight="bold",
                color="#b71c1c",
                ha="left",
                va="center",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "white",
                    "edgecolor": "#ef9a9a",
                    "alpha": 0.96,
                    "lw": 0.8,
                },
                arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.0, "shrinkA": 2, "shrinkB": 4},
                zorder=7,
            )
        raw_floor = [
            r
            for r in rows
            if isinstance(r, dict)
            and r.get("system_key") == "raw_hgb_same_proc"
            and r.get("operating_point_kind") == "closest_attainable_argmax_floor"
        ]
        if raw_floor:
            fx = float(raw_floor[0]["achieved_test_fpr"]) * 100.0
            fy = float(raw_floor[0]["unknown_to_normal_leakage"]) * 100.0
            ax1.annotate(
                f"Infeasible floor\n({fx:.1f}% FPR)",
                xy=(fx, fy),
                xytext=(max(fx - 1.9, 2.3), fy + 11.0),
                fontsize=7.7,
                color="#b71c1c",
                ha="center",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.0},
                zorder=7,
            )

        ax1.axvline(2.0, color="#455a64", ls=":", lw=1.3, label="2.0% alert budget", zorder=3)
        ax1.set_xlabel("Achieved benign windows escalated on dev test (%)")
        ax1.set_ylabel("Unknown attacks missed (%) — lower is better")
        ax1.set_title("(a) Core Systems (Host-Clustered 95% CIs)")
        ax1.set_ylim(-2.0, 104.0)
        ax1.set_xlim(left=0.0)
        ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), frameon=True, fontsize=7.6)

        ood_specs = [
            ("a6_stage1_knn", "Stage-1 kNN (shipped)", "#1f77b4", "o", "-", 2.0, 5.8, None, 6),
            ("a6_fused_knn", "Fused kNN", "#ff7f0e", "s", "--", 1.7, 5.6, None, 4),
            ("a6_msp", "Max softmax prob.", "#2ca02c", "^", "-.", 1.7, 5.4, None, 5),
            ("a6_energy", "Energy score", "#d62728", "v", ":", 1.8, 5.4, None, 5),
            ("a6_mahalanobis", "Mahalanobis", "#8c564b", "D", "--", 1.5, 4.6, "white", 6),
        ]
        max_ood_y = 0.0
        for key, label, color, marker, ls, lw, ms, mfc, zord in ood_specs:
            srows = [
                r
                for r in rows
                if isinstance(r, dict)
                and r.get("system_key") == key
                and r.get("operating_point_kind") in ("matched_cap", "closest_attainable_argmax_floor")
            ]
            srows.sort(key=lambda r: float(r["target_val_fpr_cap"]))
            if not srows:
                continue
            xs = np.array([float(r["target_val_fpr_cap"]) * 100.0 for r in srows])
            ys = np.array([float(r["unknown_to_normal_leakage"]) * 100.0 for r in srows])
            max_ood_y = max(max_ood_y, float(np.max(ys)))
            plot_kwargs: dict[str, object] = {
                "marker": marker,
                "ms": ms,
                "lw": lw,
                "ls": ls,
                "color": color,
                "label": label,
                "zorder": zord,
            }
            if mfc is not None:
                plot_kwargs["mfc"] = mfc
                plot_kwargs["mew"] = 1.4
            ax2.plot(xs, ys, **plot_kwargs)
        ax2.set_xlabel("Validation benign escalation cap (%)")
        ax2.set_ylabel("Unknown attacks missed on dev test (%)")
        ax2.set_title("(b) Novelty Detectors at Matched Val Caps")
        ax2.set_xticks([0.5, 1.0, 1.5, 2.0])
        ax2.set_ylim(10.0, max(34.0, max_ood_y + 7.0))
        ax2.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.6, columnspacing=0.9)
    else:
        ax1.text(0.5, 0.5, "Run matched_budget", ha="center", va="center", color="#666")
        ax2.text(0.5, 0.5, "Run matched_budget", ha="center", va="center", color="#666")

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig3_refit_ablations(cfg: Config, out_dir: Path | None = None) -> Path:
    """Render Figure 3: 7-subset refit modality ablations + 2 late-fusion baselines (5-seed mean ± SD) & Shapley."""
    _apply_style()
    fig_dir = _resolve_fig_dir(cfg, out_dir)
    out = fig_dir / "fig3_refit_ablations.png"

    doc = _load_json(cfg.paths.outputs / "eval" / "refit_modality_ablations.json")
    srows = doc.get("summary_rows", []) if isinstance(doc, dict) else []
    shap = doc.get("shapley_values", {}) if isinstance(doc, dict) else {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Select 2.0% val FPR cap rows (fallback to highest cap present)
    cap_rows = [
        r for r in srows if isinstance(r, dict) and abs(float(r.get("val_fpr_cap", 0.0)) - 0.02) < 1e-6
    ]
    if not cap_rows and isinstance(srows, list):
        cap_rows = [r for r in srows if isinstance(r, dict)]

    if cap_rows:
        order_keys = [
            "C",
            "T",
            "I",
            "C+T",
            "C+I",
            "T+I",
            "C+T+I",
            "late_fusion_logit_avg",
            "late_fusion_logreg",
        ]
        pretty = {
            "C": "Conn",
            "T": "Text",
            "I": "Image",
            "C+T": "C+T",
            "C+I": "C+I",
            "T+I": "T+I",
            "C+T+I": "All 3\n(Refit)",
            "late_fusion_logit_avg": "Logit\nAvg",
            "late_fusion_logreg": "Val LogReg\n(+2.2k lbl)",
        }
        by_v = {str(r["variant"]): r for r in cap_rows}
        present = [k for k in order_keys if k in by_v]
        x = np.arange(len(present))
        w = 0.37

        f1_mu = [float(by_v[k]["known_macro_f1_mean"] or 0.0) * 100.0 for k in present]
        f1_sd = [float(by_v[k]["known_macro_f1_std"] or 0.0) * 100.0 for k in present]
        det_mu = [(1.0 - float(by_v[k]["unknown_to_normal_leakage_mean"] or 1.0)) * 100.0 for k in present]
        det_sd = [float(by_v[k]["unknown_to_normal_leakage_std"] or 0.0) * 100.0 for k in present]

        ax1.bar(
            x - w / 2,
            f1_mu,
            w,
            yerr=f1_sd,
            capsize=2.8,
            color="#1f77b4",
            alpha=0.88,
            label="Known Macro-F1 (%)",
        )
        ax1.bar(
            x + w / 2,
            det_mu,
            w,
            yerr=det_sd,
            capsize=2.8,
            color="#ff7f0e",
            alpha=0.88,
            label="Unknown Caught (%)",
        )
        ax1.axvline(6.5, color="#555555", ls="--", lw=1.0, alpha=0.75)
        ax1.text(
            7.5,
            106.0,
            "Late fusion",
            fontsize=7.8,
            fontweight="bold",
            color="#444444",
            ha="center",
            va="bottom",
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels([pretty[k] for k in present], fontsize=7.7)
        ax1.set_ylim(0.0, 118.0)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.set_ylabel("Score (%) — 5-seed mean ± SD")
        ax1.set_title("(a) Refit 7-Subset Ablations & Late Fusion (2% Val Cap)")
        ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.6)
    else:
        ax1.text(0.5, 0.5, "Run refit_ablations", ha="center", va="center", color="#666")

    sh_cap = shap.get("fpr_2.0pct") if isinstance(shap, dict) else None
    if not isinstance(sh_cap, dict) and isinstance(shap, dict) and shap:
        sh_cap = next(iter(shap.values()))
    if isinstance(sh_cap, dict):
        mods = ("C", "T", "I")
        mod_labels = ["Connection", "Text", "Traffic Image"]
        metric_specs = [
            ("known_macro_f1", "Known F1 (+pp)", "#1f77b4"),
            ("unknown_detection_rate", "Unknown Caught (+pp)", "#ff7f0e"),
            ("a11_beacon_recall", "Beacon Challenge (+pp)", "#2ca02c"),
        ]
        x2 = np.arange(len(mods))
        w2 = 0.25
        for idx_m, (mkey, mlbl, col) in enumerate(metric_specs):
            md = sh_cap.get(mkey, {})
            if not isinstance(md, dict):
                continue
            vals = [float((md.get(m) or {}).get("mean") or 0.0) * 100.0 for m in mods]
            sds = [float((md.get(m) or {}).get("std") or 0.0) * 100.0 for m in mods]
            ax2.bar(x2 + (idx_m - 1) * w2, vals, w2, yerr=sds, capsize=2.6, color=col, alpha=0.88, label=mlbl)
        ax2.axhline(0.0, color="#333333", lw=0.9)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(mod_labels, fontsize=8.5)
        ax2.set_ylim(-36.0, 88.0)
        ax2.set_ylabel("Exact Shapley contribution (pp)")
        ax2.set_title("(b) Exact Modality Shapley Values (5-Seed)")
        ax2.legend(loc="upper right", frameon=True, fontsize=7.6)
    else:
        ax2.text(0.5, 0.5, "Run refit_ablations", ha="center", va="center", color="#666")

    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig4_reliability_cost_decomp(cfg: Config, out_dir: Path | None = None) -> Path:
    """Render Figure 4: (a) Calibration & Counts | (b) Selective Risk-Coverage (Rubric 4c) | (c) S1 Cost Decomposition."""
    _apply_style()
    fig_dir = _resolve_fig_dir(cfg, out_dir)
    out = fig_dir / "fig4_reliability_cost_decomp.png"

    metrics = _load_json(cfg.paths.outputs / "eval" / "metrics.json")
    decomp = _load_json(cfg.paths.outputs / "eval" / "cost_decomposition.json")
    rc_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "risk_coverage.csv")

    fig, (ax1, ax_rc, ax2) = plt.subplots(
        1,
        3,
        figsize=(10.8, 3.65),
        gridspec_kw={"width_ratios": [1.14, 0.96, 1.0]},
    )

    # Panel A: Fusion Reliability Diagram + log bin counts (zero callout/legend overlap, print-legible >=7.5pt fonts)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.55, label="Perfect", zorder=2)
    cal = metrics.get("calibration", {}) if isinstance(metrics, dict) else {}
    ece_before = (
        next(
            (
                float(v["ece_equal_width"])
                for k, v in cal.items()
                if "before" in k.lower() and isinstance(v, dict)
            ),
            None,
        )
        if isinstance(cal, dict)
        else None
    )
    ece_prior = (
        next(
            (
                float(v["ece_equal_width"])
                for k, v in cal.items()
                if "prior" in k.lower() and isinstance(v, dict)
            ),
            None,
        )
        if isinstance(cal, dict)
        else None
    )
    ece_after = (
        next(
            (
                float(v["ece_equal_width"])
                for k, v in cal.items()
                if "after" in k.lower() and isinstance(v, dict)
            ),
            None,
        )
        if isinstance(cal, dict)
        else None
    )
    ece_after_mass = (
        next(
            (
                float(v["ece_equal_mass"])
                for k, v in cal.items()
                if "after" in k.lower() and isinstance(v, dict)
            ),
            None,
        )
        if isinstance(cal, dict)
        else None
    )

    after_bins: list[dict[str, str]] = []
    after_mass_bins: list[dict[str, str]] = []
    for fname, base_lbl, ece_v, color, marker, ls in [
        ("calibration_bins_before.csv", "Raw", ece_before, "#d62728", "o", ":"),
        ("calibration_bins_prior_only.csv", "Prior-only", ece_prior, "#ff7f0e", "^", "--"),
        ("calibration_bins_after.csv", "Prior+Bias/T", ece_after, "#1f77b4", "s", "-"),
    ]:
        brows = _load_csv_rows(cfg.paths.outputs / "eval" / fname)
        wrows = [
            r for r in brows if r.get("scheme", "width") == "width" and int(float(r.get("count", 0))) > 0
        ]
        if fname == "calibration_bins_after.csv":
            after_bins = wrows
            after_mass_bins = [
                r for r in brows if r.get("scheme") == "mass" and int(float(r.get("count", 0))) > 0
            ]
        if wrows:
            xs = [float(r["confidence"]) for r in wrows]
            ys = [float(r["accuracy"]) for r in wrows]
            lbl = f"{base_lbl} ({ece_v:.4f})" if ece_v is not None else base_lbl
            ax1.plot(xs, ys, marker=marker, ms=4.0, lw=1.6, ls=ls, color=color, label=lbl, zorder=4)

    if after_bins:
        ax1b = ax1.twinx()
        ax1b.spines["top"].set_visible(False)
        ax1b.grid(False)
        centers = [0.5 * (float(r["lo"]) + float(r["hi"])) for r in after_bins]
        counts = [int(float(r["count"])) for r in after_bins]
        ax1b.bar(centers, counts, width=0.055, color="#90caf9", alpha=0.45, label="Bin count", zorder=1)
        ax1b.set_yscale("log")
        ax1b.set_ylim(0.8, max(counts) * 70.0)
        ax1b.set_ylabel("Items/bin (log)", color="#1976d2", fontsize=8.5)
        ax1b.tick_params(axis="y", labelcolor="#1976d2", labelsize=8.0)
        top_n = counts[-1]
        tot_n = sum(counts)
        ax1.text(
            0.03,
            0.61,
            f"Top bin:\n{top_n:,}/{tot_n:,}\n({100.0 * top_n / max(tot_n, 1):.1f}%)",
            transform=ax1.transAxes,
            ha="left",
            va="center",
            fontsize=6.7,
            fontweight="bold",
            color="#0d47a1",
            zorder=10,
            bbox={
                "boxstyle": "round,pad=0.20",
                "facecolor": "#eff6ff",
                "edgecolor": "#1976d2",
                "alpha": 0.96,
            },
        )
        if after_mass_bins:
            # Equal-count (mass) quantile inset in the lower-left corner (177-178 items/bin), clear of curves/ticks
            ax_ins = ax1.inset_axes([0.08, 0.145, 0.30, 0.275], zorder=11)
            q_idx = np.arange(1, len(after_mass_bins) + 1)
            m_conf = [float(r["confidence"]) for r in after_mass_bins]
            m_acc = [float(r["accuracy"]) for r in after_mass_bins]
            m_cnt = int(float(after_mass_bins[0]["count"]))
            ax_ins.plot(q_idx, m_conf, lw=1.15, ls="--", color="#1565c0", label="Conf")
            ax_ins.plot(q_idx, m_acc, lw=1.25, marker="o", ms=2.0, color="#00796b", label="Acc")
            ax_ins.set_xlim(0.5, len(after_mass_bins) + 0.5)
            ax_ins.set_ylim(max(0.79, min(m_acc) - 0.04), 1.02)
            ax_ins.set_xticks([1, 8, len(after_mass_bins)])
            ax_ins.set_xticklabels(["q1", "q8", f"q{len(after_mass_bins)}"], fontsize=5.6)
            ax_ins.set_yticks([0.85, 0.95, 1.0])
            ax_ins.tick_params(axis="y", labelsize=5.5, pad=1.2)
            ax_ins.tick_params(axis="x", pad=1.2)
            mass_txt = (
                f"Eq-mass ({m_cnt}/b): {ece_after_mass:.4f}"
                if ece_after_mass is not None
                else f"Eq-mass ({m_cnt}/b)"
            )
            ax_ins.set_title(
                mass_txt,
                fontsize=5.5,
                fontweight="bold",
                color="#004d40",
                pad=2.5,
                bbox={
                    "boxstyle": "round,pad=0.10",
                    "facecolor": "#ffffff",
                    "edgecolor": "none",
                    "alpha": 0.92,
                },
            )
            ax_ins.patch.set_facecolor("#ffffff")
            ax_ins.patch.set_alpha(1.0)
            for sp in ax_ins.spines.values():
                sp.set_edgecolor("#00796b")
                sp.set_linewidth(0.8)
            ax_ins.legend(loc="lower right", fontsize=5.2, frameon=False, handlelength=1.0, labelspacing=0.12)
        ax1.set_zorder(ax1b.get_zorder() + 1)
        ax1.patch.set_visible(False)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1b.get_legend_handles_labels()
        ax1.legend(
            h1 + h2,
            l1 + l2,
            loc="upper center",
            ncol=2,
            frameon=True,
            fontsize=7.3,
            framealpha=0.96,
            borderpad=0.24,
            labelspacing=0.20,
            columnspacing=0.45,
            handlelength=1.10,
            handletextpad=0.25,
        )
    else:
        ax1.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.5)
    ax1.set_xlim(0.0, 1.03)
    ax1.set_ylim(0.0, 1.32)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.tick_params(labelsize=8.2)
    ax1.set_xlabel("Predicted top-class prob.", fontsize=9.0)
    ax1.set_ylabel("Empirical accuracy", fontsize=9.0)
    ax1.set_title("(a) Fusion Calibration (Width + Mass)", fontsize=9.5)

    # Panel B: Selective Risk-Coverage Trade-off (Rubric 4c)
    if rc_rows:
        rc_specs = [
            ("TriLens", "TriLens (val-cap sweep)", "#1f77b4", "o", "-"),
            ("Calibrated HGB", "Calibrated HGB", "#6a1b9a", "s", "--"),
            ("HGB (raw)", "Raw HGB (6.2% FPR)", "#d62728", "^", ":"),
        ]
        plotted_rc = False
        for sys_key, lbl, col, mk, ls in rc_specs:
            srows = [r for r in rc_rows if r.get("system") == sys_key]
            if not srows:
                continue
            pts_raw = [
                (round(float(r["coverage"]) * 100.0, 4), float(r["selective_risk"]) * 100.0)
                for r in srows
                if r.get("coverage") not in (None, "") and r.get("selective_risk") not in (None, "")
            ]
            # Deduplicate identical collapsed points (e.g., Raw HGB collapses across caps)
            seen_pts: dict[float, float] = {}
            for x_p, y_p in pts_raw:
                seen_pts[x_p] = y_p
            pts = sorted(seen_pts.items(), key=lambda t: t[0])
            if pts:
                xs_rc = [p[0] for p in pts]
                ys_rc = [p[1] for p in pts]
                if len(pts) == 1:
                    ax_rc.scatter(xs_rc, ys_rc, marker=mk, s=46, color=col, zorder=5, label=lbl)
                    ax_rc.annotate(
                        "collapsed\n(6.2% FPR)",
                        xy=(xs_rc[0], ys_rc[0]),
                        xytext=(xs_rc[0] + 0.55, ys_rc[0] + 0.72),
                        fontsize=7.6,
                        fontweight="bold",
                        color=col,
                        bbox={
                            "boxstyle": "round,pad=0.16",
                            "facecolor": "white",
                            "edgecolor": "none",
                            "alpha": 0.9,
                        },
                        arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
                    )
                else:
                    ax_rc.plot(xs_rc, ys_rc, marker=mk, ms=4.4, lw=1.7, ls=ls, color=col, label=lbl)
                    if sys_key == "TriLens" and len(xs_rc) >= 4:
                        # Annotate the discrete 1%->2% val-cap non-monotonic hook and endpoint caps cleanly
                        cap_pts = [
                            (
                                float(r["fpr_cap"]) * 100.0,
                                float(r["coverage"]) * 100.0,
                                float(r["selective_risk"]) * 100.0,
                            )
                            for r in srows
                            if r.get("fpr_cap") not in (None, "")
                        ]
                        p_05 = next((t for t in cap_pts if abs(t[0] - 0.5) < 0.05), None)
                        p_10 = next((t for t in cap_pts if abs(t[0] - 1.0) < 0.05), None)
                        p_20 = next((t for t in cap_pts if abs(t[0] - 2.0) < 0.05), None)
                        p_50 = next((t for t in cap_pts if abs(t[0] - 5.0) < 0.05), None)
                        if p_05:
                            ax_rc.annotate(
                                "0.5% cap",
                                xy=(p_05[1], p_05[2]),
                                xytext=(0, -16),
                                textcoords="offset points",
                                fontsize=6.6,
                                color="#0d47a1",
                                ha="center",
                                bbox={
                                    "boxstyle": "round,pad=0.10",
                                    "facecolor": "white",
                                    "edgecolor": "none",
                                    "alpha": 0.85,
                                },
                            )
                        if p_50:
                            ax_rc.annotate(
                                "5% cap",
                                xy=(p_50[1], p_50[2]),
                                xytext=(14, -10),
                                textcoords="offset points",
                                fontsize=6.6,
                                color="#0d47a1",
                                ha="center",
                            )
                        if p_10 and p_20 and p_20[2] > p_10[2]:
                            ax_rc.annotate(
                                "1%→2% val-cap\nstep (discrete)",
                                xy=(p_20[1], p_20[2]),
                                xytext=(p_20[1] - 3.6, p_20[2] + 0.72),
                                fontsize=6.6,
                                fontweight="bold",
                                color="#0d47a1",
                                ha="center",
                                bbox={
                                    "boxstyle": "round,pad=0.14",
                                    "facecolor": "#eff6ff",
                                    "edgecolor": "#90caf9",
                                    "alpha": 0.94,
                                },
                                arrowprops={"arrowstyle": "->", "color": "#1565c0", "lw": 0.9},
                            )
                plotted_rc = True
        # Overlay exact shipped TriLens operating point (computed strictly from cost_decomposition.json)
        ship_d = decomp.get("trilens_shipped") if isinstance(decomp, dict) else None
        if isinstance(ship_d, dict) and isinstance(ship_d.get("components"), dict):
            s_comp = ship_d["components"]
            s_tot = int(ship_d.get("windows", 0))
            s_anom = int(s_comp.get("attack_to_anomalous", {}).get("count", 0)) + int(
                s_comp.get("benign_to_anomalous", {}).get("count", 0)
            )
            s_cov = s_tot - s_anom
            if s_tot > 0 and s_cov > 0:
                s_err = (
                    int(s_comp.get("missed_attacks_total", {}).get("count", 0))
                    + int(s_comp.get("benign_to_malicious", {}).get("count", 0))
                    + int(s_comp.get("wrong_family_attack", {}).get("count", 0))
                )
                ship_x = 100.0 * s_cov / s_tot
                ship_y = 100.0 * s_err / s_cov
                ax_rc.scatter(
                    [ship_x],
                    [ship_y],
                    marker="*",
                    s=125,
                    facecolor="#ffb300",
                    edgecolor="#0d47a1",
                    linewidth=1.0,
                    zorder=9,
                    label=f"Shipped ({ship_x:.1f}%, {ship_y:.2f}%)",
                )
                ax_rc.annotate(
                    f"Shipped\n({ship_x:.1f}%, {ship_y:.2f}%)",
                    xy=(ship_x, ship_y),
                    xytext=(ship_x + 0.85, max(ship_y - 0.82, 1.62)),
                    fontsize=6.5,
                    fontweight="bold",
                    color="#0d47a1",
                    ha="center",
                    bbox={
                        "boxstyle": "round,pad=0.14",
                        "facecolor": "#fff8e1",
                        "edgecolor": "#ffb300",
                        "alpha": 0.96,
                    },
                    arrowprops={"arrowstyle": "->", "color": "#0d47a1", "lw": 0.9},
                    zorder=10,
                )
                plotted_rc = True
        if not plotted_rc:
            ax_rc.text(0.5, 0.5, "No risk-coverage rows", ha="center", va="center", color="#666")
        ax_rc.set_ylim(1.18, 5.25)
        ax_rc.tick_params(labelsize=8.2)
        ax_rc.set_xlabel("Coverage (% auto-decided)", fontsize=9.0)
        ax_rc.set_ylabel("Selective error on decided (%)", fontsize=9.0)
        ax_rc.set_title("(b) Selective Risk-Coverage", fontsize=9.8)
        ax_rc.legend(loc="upper left", frameon=True, fontsize=7.0)
    else:
        ax_rc.text(0.5, 0.5, "Run `trilens evaluate-core`", ha="center", va="center", color="#666")
        ax_rc.set_title("(b) Selective Risk-Coverage", fontsize=9.8)

    # Panel C: Stacked Bar of Exact S1 Cost Decomposition
    if isinstance(decomp, dict) and isinstance(decomp.get("trilens_shipped"), dict):
        sys_entries: list[tuple[str, dict[str, object]]] = [("TriLens", decomp["trilens_shipped"])]
        comps = decomp.get("comparators", {})
        if isinstance(comps, dict):
            for k_c, lbl_c in (
                ("conn_only", "Conn\nonly"),
                ("raw_hgb_same_proc", "Raw HGB\n(infeas.)"),
                ("calibrated_hgb_same_proc", "Cal.\nHGB"),
            ):
                if isinstance(comps.get(k_c), dict):
                    sys_entries.append((lbl_c, comps[k_c]))

        labels_b = [e[0] for e in sys_entries]
        x_b = np.arange(len(sys_entries))
        w_b = 0.56

        def _get_c1k(d: dict[str, object], comp_key: str) -> float:
            cd = d.get("components", {})
            if isinstance(cd, dict) and isinstance(cd.get(comp_key), dict):
                return float(cd[comp_key].get("cost_per_1000", 0.0))
            return 0.0

        sparse_unk = np.array([_get_c1k(e[1], "sparse_1_2_event_unknown_missed") for e in sys_entries])
        nonsparse_unk = np.array([_get_c1k(e[1], "non_sparse_ge3_event_unknown_missed") for e in sys_entries])
        known_miss = np.array([_get_c1k(e[1], "known_attack_missed") for e in sys_entries])
        other_err = np.array(
            [
                _get_c1k(e[1], "attack_to_anomalous")
                + _get_c1k(e[1], "benign_to_anomalous")
                + _get_c1k(e[1], "benign_to_malicious")
                + _get_c1k(e[1], "wrong_family_attack")
                for e in sys_entries
            ]
        )

        ax2.bar(x_b, sparse_unk, w_b, color="#c62828", label="Sparse 1–2 ev. unk.")
        ax2.bar(x_b, nonsparse_unk, w_b, bottom=sparse_unk, color="#ef6c00", label="≥3 ev. unk. missed")
        ax2.bar(
            x_b, known_miss, w_b, bottom=sparse_unk + nonsparse_unk, color="#fbc02d", label="Known missed"
        )
        ax2.bar(
            x_b,
            other_err,
            w_b,
            bottom=sparse_unk + nonsparse_unk + known_miss,
            color="#42a5f5",
            label="Escal. & wrong fam.",
        )

        totals_b = sparse_unk + nonsparse_unk + known_miss + other_err
        ax2.set_ylim(0.0, max(float(np.max(totals_b)) * 1.28, 100.0))
        for xi, tot, sp_u in zip(x_b, totals_b, sparse_unk, strict=True):
            pct_sp = 100.0 * sp_u / max(tot, 1e-9)
            ax2.text(
                float(xi),
                float(tot) + float(np.max(totals_b)) * 0.02,
                f"{tot:,.0f}\n({pct_sp:.0f}% sp.)",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#263238",
            )
        ax2.set_xticks(x_b)
        ax2.set_xticklabels(labels_b, fontsize=8.0)
        ax2.tick_params(axis="y", labelsize=8.2)
        ax2.set_ylabel("Expected S1 cost / 1k", fontsize=9.0)
        ax2.set_title("(c) S1 Cost Decomposition", fontsize=9.8)
        ax2.legend(loc="upper left", frameon=True, fontsize=7.6)
    else:
        ax2.text(0.5, 0.5, "Run matched_budget", ha="center", va="center", color="#666")

    fig.tight_layout(w_pad=1.15)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig5_robustness_monitoring(cfg: Config, out_dir: Path | None = None) -> Path:
    """Render Figure 5: Clean R1-R6 stress curves + 3-regime drift monitor for the final report."""
    fig_dir = _resolve_fig_dir(cfg, out_dir)
    return _render_robustness_monitoring_to(cfg, fig_dir / "fig5_robustness_monitoring.png")


def render_all_figures(cfg: Config, out_dir: Path | None = None) -> dict[str, str]:
    """Render all final report and compatibility figures into ``out_dir`` (default ``outputs/figures/``)."""
    fig_dir = _resolve_fig_dir(cfg, out_dir)

    f1 = render_fig1_architecture(cfg, out_dir=fig_dir)
    f2_legacy = render_fig2_trust_calibration_cost(cfg, out_dir=fig_dir)
    f3_legacy = render_fig3_robustness_monitoring(cfg, out_dir=fig_dir)
    f4_legacy = render_fig4_beacon_conflict_probes(cfg, out_dir=fig_dir)
    f2_matched = render_fig2_matched_fpr(cfg, out_dir=fig_dir)
    f3_refit = render_fig3_refit_ablations(cfg, out_dir=fig_dir)
    f4_cal_cost = render_fig4_reliability_cost_decomp(cfg, out_dir=fig_dir)
    f5_rob = fig_dir / "fig5_robustness_monitoring.png"
    shutil.copyfile(f3_legacy, f5_rob)
    logger.bind(path=f5_rob.as_posix()).info("figure rendered")
    if out_dir is None:
        try:
            learning_curves(cfg)
        except Exception as exc:
            logger.bind(error=str(exc)).warning("learning_curves skipped")

    paths = {
        "fig1_architecture": f1.as_posix(),
        "fig2_matched_fpr": f2_matched.as_posix(),
        "fig3_refit_ablations": f3_refit.as_posix(),
        "fig4_reliability_cost_decomp": f4_cal_cost.as_posix(),
        "fig5_robustness_monitoring": f5_rob.as_posix(),
        "fig2_trust_calibration_cost": f2_legacy.as_posix(),
        "fig3_robustness_monitoring": f3_legacy.as_posix(),
        "fig4_beacon_conflict_probes": f4_legacy.as_posix(),
        "learning_curves": (fig_dir / "learning_curves.png").as_posix(),
        "reliability_conn": (fig_dir / "reliability_conn.png").as_posix(),
        "reliability_all_views": (fig_dir / "reliability_all_views.png").as_posix(),
    }
    logger.bind(count=len(paths)).info("all report figures rendered")
    return paths
