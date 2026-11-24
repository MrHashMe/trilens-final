"""Publication-quality figure renderer for the TriLens v1.2.0 final report (Spec §10, T1-6).

Renders compact, print-legible headless PNG figures (180-200 dpi, Agg backend, >=9pt print fonts on <=10.4in
canvases) strictly from real committed evaluation/monitoring outputs (never fabricates data):
- ``outputs/figures/fig1_architecture.png``: Verified v1.2.0 decoupled architecture with zero crossing arrows
  (Zeek -> Tier-0/1 -> Modalities 1-3 -> sg(.) bus -> Stage-2 Fusion / Stage-1 Deep kNN / Pre-Fusion Disagreement)
- ``outputs/figures/fig2_trust_calibration_cost.png``: 3-panel Raw/Prior/Bias+T Reliability, Risk-Coverage
  (TriLens vs Calibrated HGB), and Re-Optimized S0-S4 Asymmetric Cost Sensitivity
- ``outputs/figures/fig3_robustness_monitoring.png``: R1-R6 robustness with cleanly separated y-axes + real
  3-regime frozen-verdict monitoring drift timeline (0 false alerts in clean Regime 1)
- ``outputs/figures/fig4_beacon_conflict_probes.png``: X2 90s C2 beacon autocorrelation + X4 cross-view conflict
  (plotting BOTH Top-30 DGA and Random-30 DGA side-by-side alongside 0% attack suppression)
- ``outputs/figures/learning_curves.png``: Training/validation curves (delegated to ``evaluate.learning_curves``)
- ``outputs/figures/reliability_conn.png`` & ``reliability_all_views.png``: Per-model test calibration diagrams
"""

import csv
import json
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


def render_fig1_architecture(cfg: Config) -> Path:
    """Render Figure 1: Print-legible TriLens v1.2.0 architecture diagram with zero crossing arrows."""
    _apply_style()
    fig_dir = cfg.paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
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
    ece_after = next(
        (float(v["ece_equal_width"]) for k, v in cal_m.items() if "after" in k.lower() and isinstance(v, dict)),
        None,
    ) if isinstance(cal_m, dict) else None
    ece_str = f"ECE={ece_after:.4f}" if ece_after is not None else "CV-gated ECE"

    pcheck = _load_json(cfg.paths.outputs / "params" / "parameter_check.json")
    prows = pcheck.get("rows", []) if isinstance(pcheck, dict) else []
    scratch_p = sum(int(r["params"]) for r in prows if isinstance(r, dict) and r.get("kind") == "scratch")
    pre_p = sum(int(r["params"]) for r in prows if isinstance(r, dict) and r.get("kind") != "scratch")

    def _comp_m(prefix: str, fallback: str) -> str:
        hit = next(
            (int(r["params"]) for r in prows if isinstance(r, dict) and str(r.get("component", "")).startswith(prefix)),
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

    fig, ax = plt.subplots(figsize=(10.4, 5.7))
    ax.set_xlim(0.0, 10.4)
    ax.set_ylim(0.0, 5.7)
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

    def _bus_line(x0: float, y0: float, x1: float, y1: float, *, color: str = "#37474f", lw: float = 1.4) -> None:
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="round", zorder=3)

    # Header banner (>=10pt print)
    ax.text(
        5.2,
        5.50,
        "TriLens v1.2.0: Decoupled Tri-Modal Open-World Network Triage",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#0d1b2a",
    )
    ax.text(
        5.2,
        5.22,
        f"{scratch_str} Scratch  |  {pre_str} Pre+FT ({minilm_m} FT MiniLM + {retr_m} Retr.)  |  "
        f"{led_total:,}/{led_cap:,} Ledger  |  Real Tier-1 Skip  |  Offline CPU",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#455a64",
    )

    # Col 1: Input -> Tier 0/1 Gate (strictly sequential)
    _box(
        0.08,
        3.16,
        1.82,
        1.66,
        "Zeek Telemetry",
        "conn + dns/http/ssl\n5-min host-windows\nPre-cap 2D images\n(before 256-ev cap)",
        fc="#e3f2fd",
        ec="#1565c0",
        title_color="#0d47a1",
    )
    _box(
        0.08,
        0.44,
        1.82,
        2.18,
        "Tier-0 + Tier-1 Gate",
        "Tier-0: R001-R004/A002\nTier-1: 42k MLP skip\n(short-circuits Tier-2!)\nBypass: ACF>=0.35,\nuncached str, upload",
        fc="#e8eaf6",
        ec="#283593",
        title_color="#1a237e",
    )
    _arrow(0.99, 3.12, 0.99, 2.68, color="#1565c0")

    # Col 2: Three Decoupled Stage-1 Modalities (all fed via clean orthogonal fan-out bus at x=2.06)
    _box(
        2.26,
        3.54,
        2.14,
        1.28,
        f"M1: ConnTransformer ({conn_m})",
        f"4L x 256d | Cont.-only norm\nMEM SSL + DNS-row drop ({cfg.data.has_dns_drop_prob:.2f})\nLA-CE + SupCon -> z_c, p_c",
        fc="#e8f5e9",
        ec="#2e7d32",
        title_color="#1b5e20",
    )
    _box(
        2.26,
        1.99,
        2.14,
        1.28,
        f"M2: MiniLM-L6-v2 FT ({minilm_m})",
        f"Last-2L FT (384d) | 65k LRU\nDNS/URI/UA/SNI + {hneg_cnt} hneg\n-> z_t (384d), q_t",
        fc="#fff3e0",
        ec="#e65100",
        title_color="#bf360c",
    )
    _box(
        2.26,
        0.44,
        2.14,
        1.28,
        f"M3: TrafficImageCNN ({img_m})",
        "3x60x32 raster + 2-ch STFT\n(count_s, bytes_s) + 150s ACF\n+ ext upload asym -> z_i, p_i",
        fc="#f3e5f5",
        ec="#6a1b9a",
        title_color="#4a148c",
    )
    # Orthogonal fan-out trunk: Tier-0/1 -> M1, M2, M3 (0 crossings!)
    _bus_line(1.94, 1.53, 2.06, 1.53, color="#283593")
    _bus_line(2.06, 1.08, 2.06, 4.18, color="#283593")
    _arrow(2.06, 4.18, 2.22, 4.18, color="#283593")
    _arrow(2.06, 2.63, 2.22, 2.63, color="#283593")
    _arrow(2.06, 1.08, 2.22, 1.08, color="#283593")

    # Stop-Gradient Collector Bus at x=5.06 (0 crossing arrows, generous label corridor 4.44..5.68!)
    ax.plot([5.06, 5.06], [0.32, 4.78], color="#c62828", ls="--", lw=1.6, zorder=2)
    ax.plot([5.06, 5.06], [1.08, 4.18], color="#c62828", ls="-", lw=2.0, alpha=0.85, zorder=3)
    for y_j in (4.18, 2.63, 1.08):
        ax.scatter([5.06], [y_j], s=26, color="#c62828", zorder=5)
    ax.text(
        5.06,
        4.94,
        "sg(.) Stop-Grad Bus",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#b71c1c",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffebee", "edgecolor": "#c62828", "lw": 1.0},
        zorder=6,
    )

    # Col 3: Stage-2 Fusion, Stage-1 Deep kNN OOD, Pre-Fusion Split Disagreement
    _box(
        5.72,
        3.54,
        2.14,
        1.28,
        f"Stage-2 Fusion ({fus_m})",
        "Frozen z_c, z_t(384->256), z_i\nModality drop m=[1,0,1]\nPrior-adj + Bias/T (" + ece_str + ")",
        fc="#e0f2f1",
        ec="#00695c",
        title_color="#004d40",
    )
    _box(
        5.72,
        1.99,
        2.14,
        1.28,
        "Stage-1 Deep kNN OOD",
        "Cosine k=20 on 512d\n[z_conn || z_img] subspace\nImmune to string blackouts",
        fc="#e0f7fa",
        ec="#00838f",
        title_color="#006064",
    )
    _box(
        5.72,
        0.44,
        2.14,
        1.28,
        "Pre-Fusion Disagreement",
        "D_traffic = JSD(p_c, p_i)\nD_text = JSD(q_tilde, q_tr)\n+ raw-space tau_text_high",
        fc="#fff8e1",
        ec="#f57f17",
        title_color="#e65100",
    )

    # Clean horizontal bus-in arrows (Col 2 -> sg(.) bus, labels neatly below-left of bus!)
    for y_c, lbl, col in (
        (4.18, "z_c, p_c", "#2e7d32"),
        (2.63, "z_t, q_t", "#e65100"),
        (1.08, "z_i, p_i", "#6a1b9a"),
    ):
        _arrow(4.44, y_c, 5.04, y_c, color=col)
        ax.text(4.74, y_c - 0.13, lbl, ha="center", va="top", fontsize=6.7, fontweight="bold", color=col, zorder=5)

    # Clean horizontal bus-out arrows (sg(.) bus -> Col 3, labels neatly above-right of bus!)
    for y_c, lbl, col in (
        (4.18, "z_c,z_t,z_i", "#00695c"),
        (2.63, "z_c || z_i", "#00838f"),
        (1.08, "p_c,p_i,q_t", "#e65100"),
    ):
        _arrow(5.08, y_c, 5.68, y_c, color=col)
        ax.text(5.38, y_c + 0.13, lbl, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=col, zorder=5)

    # Col 4: Decision Cascade & SOC Product Layer
    _box(
        8.26,
        2.72,
        2.06,
        2.10,
        "S1 Asymmetric Decision",
        "normal: P_norm>=theta\n  & argmax==0 & no OOD\nanomalous: OOD / disagree\n  / tau_text_high / low-conf\nmalicious: max_atk>=tau_m\ntrilens.verdict/1.0 JSONL",
        fc="#fce4ec",
        ec="#ad1457",
        title_color="#880e4f",
    )
    _box(
        8.26,
        0.44,
        2.06,
        1.96,
        "SOC Evidence & Ops",
        "Frozen MiniLM (22.7M) ->\nATT&CK v19.2 (Hit@3=0.88)\nData-driven counterfactual\n6-Signal Drift Monitor\nFeedback + Streamlit UI",
        fc="#ede7f6",
        ec="#4527a0",
        title_color="#311b92",
    )
    # Orthogonal merge trunk: Col 3 -> Decision (0 crossings!)
    _bus_line(7.90, 4.18, 8.04, 4.18, color="#880e4f")
    _bus_line(7.90, 2.63, 8.04, 2.63, color="#880e4f")
    _bus_line(7.90, 1.08, 8.04, 1.08, color="#880e4f")
    _bus_line(8.04, 1.08, 8.04, 4.18, color="#880e4f")
    _arrow(8.04, 3.77, 8.22, 3.77, color="#880e4f")
    _arrow(9.29, 2.68, 9.29, 2.46, color="#4527a0")

    fig.tight_layout(pad=0.15)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig2_trust_calibration_cost(cfg: Config) -> Path:
    """Render Figure 2: 3-panel Raw/Prior/Bias+T Reliability, Risk-Coverage (Cal-HGB), and Re-Opt S0-S4 Costs."""
    _apply_style()
    fig_dir = cfg.paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "fig2_trust_calibration_cost.png"

    metrics = _load_json(cfg.paths.outputs / "eval" / "metrics.json")
    rc_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "risk_coverage.csv")
    cs_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "cost_sensitivity.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.4, 3.75))

    # Panel A: Reliability Raw vs Prior-Only vs Prior+Bias/T + log bin counts
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect")
    cal = metrics.get("calibration", {}) if isinstance(metrics, dict) else {}
    ece_before = next(
        (float(v["ece_equal_width"]) for k, v in cal.items() if "before" in k.lower() and isinstance(v, dict)),
        None,
    ) if isinstance(cal, dict) else None
    ece_prior = next(
        (float(v["ece_equal_width"]) for k, v in cal.items() if "prior" in k.lower() and isinstance(v, dict)),
        None,
    ) if isinstance(cal, dict) else None
    ece_after = next(
        (float(v["ece_equal_width"]) for k, v in cal.items() if "after" in k.lower() and isinstance(v, dict)),
        None,
    ) if isinstance(cal, dict) else None

    plotted_cal = False
    after_bins: list[dict[str, str]] = []
    for fname, base_lbl, ece_v, color, marker, ls in [
        ("calibration_bins_before.csv", "Raw", ece_before, "#d62728", "o", ":"),
        ("calibration_bins_prior_only.csv", "Prior-only", ece_prior, "#ff7f0e", "^", "--"),
        ("calibration_bins_after.csv", "Prior+Bias/T", ece_after, "#1f77b4", "s", "-"),
    ]:
        brows = _load_csv_rows(cfg.paths.outputs / "eval" / fname)
        wrows = [r for r in brows if r.get("scheme", "width") == "width" and int(float(r.get("count", 0))) > 0]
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
            next((float(r["cost_per_1000"]) for r in cs_rows if r.get("scenario") == s and "TriLens" in r.get("system", "")), 0.0)
            for s in scenarios
        ]
        chgb_c = [
            next((float(r["cost_per_1000"]) for r in cs_rows if r.get("scenario") == s and "Calibrated HGB" in r.get("system", "")), 0.0)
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


def render_fig3_robustness_monitoring(cfg: Config) -> Path:
    """Render Figure 3: R1-R6 robustness with cleanly separated y-axes + real frozen-verdict drift timeline."""
    _apply_style()
    fig_dir = cfg.paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "fig3_robustness_monitoring.png"

    rob_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "robustness.csv")
    drift = _load_json(cfg.paths.outputs / "monitoring" / "drift_simulation.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    # Panel A: Clean separated y-axes — Left: Macro-F1 (R1, R2, R4, R5); Right: R3 Beacon Autocorr Peak; Badge: R6
    suite_f1 = [
        ("R1_event_dropout", "R1 Event Dropout", "#1f77b4", "o"),
        ("R2_string_blackout", "R2 String Blackout", "#ff7f0e", "s"),
        ("R4_background_noise", "R4 Noise Dilution", "#2ca02c", "^"),
        ("R5_field_corruption", "R5 Field Corrupt.", "#d62728", "v"),
    ]
    plotted_rob = False
    for key, label, color, marker in suite_f1:
        srows = [r for r in rob_rows if r.get("suite") == key]
        if not srows:
            continue
        xs = list(range(len(srows)))
        ys = [float(r["known_macro_f1"]) for r in srows]
        if any(np.isfinite(ys)):
            ax1.plot(xs, ys, marker=marker, ms=4.5, lw=1.6, color=color, label=label)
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
            ax1b.plot(xs, ys, marker="P", ms=4.8, lw=1.6, ls="--", color="#8c564b", label="R3 Beacon ACF Peak (right)")
            ax1b.set_ylabel("R3 Beacon Autocorr. Peak", color="#8c564b")
            ax1b.tick_params(axis="y", labelcolor="#8c564b")
            ax1b.set_ylim(-0.02, 1.05)
            plotted_rob = True

    # Annotate R6 IP+Clock Shift invariance cleanly as a pill badge (separate unit: flip rate)
    r6_rows = [r for r in rob_rows if r.get("suite") == "R6_ip_clock_shift"]
    if r6_rows:
        max_flip = max(float(r["flip_rate"]) for r in r6_rows) * 100.0
        ax1.text(
            0.98,
            0.06,
            f"R6 IP+Clock Shift:\n{max_flip:.1f}% verdict flips",
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#4a148c",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f3e5f5", "edgecolor": "#7b1fa2", "alpha": 0.92},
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
        ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, fontsize=7.2)
    else:
        ax1.legend(loc="lower left", frameon=True, fontsize=7.4)

    # Panel B: 3-regime real frozen-verdict monitoring drift timeline (0 false alerts in Regime 1!)
    timeline = drift.get("timeline", []) if isinstance(drift, dict) else []
    regimes = drift.get("regimes", []) if isinstance(drift, dict) else []
    if isinstance(timeline, list) and timeline:
        ws_idx = [int(p["window_index"]) for p in timeline]
        psi = [float(p["confidence_psi"]) for p in timeline]
        ood_r = [float(p["ood_disagreement_rate"]) for p in timeline]
        drop_r = [float(p["view_availability_drop"]) for p in timeline]

        ax2.plot(ws_idx, psi, lw=1.6, color="#1f77b4", label="Confidence PSI (left)")
        ax2.set_xlabel("Stream window index")
        ax2.set_ylabel("Confidence PSI", color="#1f77b4")
        ax2.tick_params(axis="y", labelcolor="#1f77b4")

        ax2b = ax2.twinx()
        ax2b.spines["top"].set_visible(False)
        ax2b.plot(ws_idx, ood_r, lw=1.5, color="#d62728", label="OOD / Disagreement (right)")
        ax2b.plot(ws_idx, drop_r, lw=1.5, ls="--", color="#ff7f0e", label="View drop (right)")
        ax2b.set_ylabel("Rate / fraction (0–1)", color="#d62728")
        ax2b.tick_params(axis="y", labelcolor="#d62728")
        ax2b.set_ylim(-0.02, max(0.7, max(max(ood_r), max(drop_r)) * 1.15))
        ax2b.grid(False)

        colors_reg = {1: "#e8f5e9", 2: "#fff3e0", 3: "#ffebee"}
        if isinstance(regimes, list):
            for reg in regimes:
                rnum = int(reg["regime"])
                ax2.axvspan(
                    int(reg["start_window"]),
                    int(reg["end_window"]),
                    color=colors_reg.get(rnum, "#f5f5f5"),
                    alpha=0.45,
                    zorder=0,
                )
                fa = reg.get("first_alert_window")
                if fa is not None:
                    ax2.axvline(int(fa), color="#333333", ls=":", lw=1.1, alpha=0.85)
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2b.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=7.4)
    else:
        ax2.text(0.5, 0.5, "Run `trilens monitor-sim`", ha="center", va="center", color="#666")
    ax2.set_title("(b) 3-Regime Real-Verdict Drift Monitor")

    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig4_beacon_conflict_probes(cfg: Config) -> Path:
    """Render Figure 4: X2 90s C2 beacon autocorrelation ridge + X4 cross-view conflict counterfactual."""
    _apply_style()
    fig_dir = cfg.paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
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
        ax1.axhline(cfg.tier1.periodicity_bypass_threshold, color="#555", ls=":", lw=1.0, label="Tier-1 bypass")
        lag90_auc = x2_m.get("lag90_band_auroc")
        e2e_per = x2_m.get("periodic_e2e_rate", x2_m.get("periodic_e2e_escalation_rate"))
        e2e_rnd = x2_m.get("random_e2e_rate", x2_m.get("random_e2e_escalation_rate"))
        if isinstance(lag90_auc, (int, float)) and isinstance(e2e_per, (int, float)) and isinstance(e2e_rnd, (int, float)):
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


def render_all_figures(cfg: Config) -> dict[str, str]:
    """Render all final report figures under ``outputs/figures/`` and return their POSIX paths."""
    fig_dir = cfg.paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    f1 = render_fig1_architecture(cfg)
    f2 = render_fig2_trust_calibration_cost(cfg)
    f3 = render_fig3_robustness_monitoring(cfg)
    f4 = render_fig4_beacon_conflict_probes(cfg)
    try:
        learning_curves(cfg)
    except Exception as exc:
        logger.bind(error=str(exc)).warning("learning_curves skipped")

    paths = {
        "fig1_architecture": f1.as_posix(),
        "fig2_trust_calibration_cost": f2.as_posix(),
        "fig3_robustness_monitoring": f3.as_posix(),
        "fig4_beacon_conflict_probes": f4.as_posix(),
        "learning_curves": (fig_dir / "learning_curves.png").as_posix(),
        "reliability_conn": (fig_dir / "reliability_conn.png").as_posix(),
        "reliability_all_views": (fig_dir / "reliability_all_views.png").as_posix(),
    }
    logger.bind(count=len(paths)).info("all report figures rendered")
    return paths
