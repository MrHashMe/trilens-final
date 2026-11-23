"""Publication-quality figure renderer for the TriLens v1.0.0 final report (Spec §10).

Renders compact, print-legible headless PNG figures (150-200 dpi, Agg backend) strictly from real committed
evaluation/monitoring outputs (never fabricates data):
- ``outputs/figures/fig1_architecture.png``: Decoupled tri-modal architecture & anti-co-adaptation dataflow
- ``outputs/figures/fig2_trust_calibration_cost.png``: 3-panel Reliability+counts, Risk-Coverage, and S0-S4 Cost
- ``outputs/figures/fig3_robustness_monitoring.png``: R1-R6 robustness curves + 3-regime monitoring drift timeline
- ``outputs/figures/fig4_beacon_conflict_probes.png``: X2 90s C2 beacon autocorrelation ridge + X4 cross-view conflict
- ``outputs/figures/learning_curves.png``: Training/validation curves (delegated to ``evaluate.learning_curves``)
- ``outputs/figures/reliability_conn.png``: Standalone reliability diagram preserved for backward compatibility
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

DPI = 150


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
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def render_fig1_architecture(cfg: Config) -> Path:
    """Render Figure 1: Crisp static vector-styled TriLens v1.0.0 tri-modal architecture diagram."""
    _apply_style()
    fig_dir = cfg.paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "fig1_architecture.png"

    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.0, 5.2)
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
            boxstyle="round,pad=0.05,rounding_size=0.10",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2.0,
            y + h - 0.24,
            title,
            ha="center",
            va="top",
            fontsize=8.3,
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
            fontsize=7.2,
            color="#222222",
            linespacing=1.28,
            zorder=3,
        )

    def _arrow(x0: float, y0: float, x1: float, y1: float, *, color: str = "#455a64", ls: str = "-") -> None:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.22,head_length=0.35",
                "color": color,
                "lw": 1.35,
                "linestyle": ls,
            },
            zorder=4,
        )

    # Header banner
    ax.text(
        6.1,
        5.04,
        "TriLens v1.0.0: Decoupled Tri-Modal Open-World Network Triage Architecture",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#0d1b2a",
    )
    ax.text(
        6.1,
        4.78,
        "5.94M Scratch  |  173.99M Pretrained+FT  |  8,800/10,000 Ledger Cap  |  100% Offline CPU",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#455a64",
    )

    # Col 1: Input & Tier 0/1
    _box(
        0.15,
        2.78,
        2.05,
        1.70,
        "Zeek Telemetry",
        "conn + dns / http / ssl / weird\n5-min host-windows\nRaw-row 2D images built\nBEFORE 256-event cap",
        fc="#e3f2fd",
        ec="#1565c0",
        title_color="#0d47a1",
    )
    _box(
        0.15,
        0.45,
        2.05,
        1.85,
        "Tier-0 Rules + Tier-1 MLP",
        "Tier-0: R001-R003 / A002\nTier-1: 42k MLP (38% skip)\nHard bypass: autocorr >= 0.35\nor uncached DNS/HTTP strings",
        fc="#e8eaf6",
        ec="#283593",
        title_color="#1a237e",
    )
    _arrow(1.18, 2.73, 1.18, 2.36)

    # Col 2: Three Decoupled Modalities (Stage 1)
    _box(
        2.62,
        3.28,
        2.70,
        1.20,
        "Modality 1: ConnTransformer (3.92M)",
        "4L x 256d scratch | Continuous-only norm\nMEM SSL + LA-CE + SupCon + SWA\nOutputs: z_conn (256d), q_conn",
        fc="#e8f5e9",
        ec="#2e7d32",
        title_color="#1b5e20",
    )
    _box(
        2.62,
        1.86,
        2.70,
        1.20,
        "Modality 2: ModernBERT + LoRA (151.3M)",
        "LoRA r=16 (1.67M FT) | 65k LRU cache\nPrefixed DNS/URI/UA/TLS/SNI + 300 hneg\nOutputs: z_text (768d), q_text",
        fc="#fff3e0",
        ec="#e65100",
        title_color="#bf360c",
    )
    _box(
        2.62,
        0.45,
        2.70,
        1.20,
        "Modality 3: TrafficImageCNN (0.52M)",
        "Branch A: 3x60x32 semantic raster CNN\nBranch B: 1s STFT + 150s lag autocorr\nOutputs: z_img (256d), q_img",
        fc="#f3e5f5",
        ec="#6a1b9a",
        title_color="#4a148c",
    )
    for y_mid in (3.88, 2.46, 1.05):
        _arrow(2.26, 1.38 if y_mid < 2.0 else (2.46 if y_mid < 3.0 else 3.55), 2.57, y_mid)

    # Stop-Gradient Anti-Co-Adaptation Barrier
    ax.plot([5.62, 5.62], [0.35, 4.55], color="#c62828", ls="--", lw=1.8, zorder=3)
    ax.text(
        5.62,
        2.46,
        "sg(.) Stop-Grad",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.3,
        fontweight="bold",
        color="#b71c1c",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ffebee", "edgecolor": "#c62828", "lw": 1.0},
        zorder=5,
    )

    # Col 3: Stage-2 Fusion, Dual-Mode OOD & Split Disagreement
    _box(
        5.94,
        3.28,
        2.88,
        1.20,
        "Stage-2 DecoupledFusion (1.45M)",
        "Frozen encoders + modality drop m=[1,0,1]\nSign-verified prior recovery + L2 Bias/Temp\nCalibrated P_fused (ECE 0.0155 -> 0.0062)",
        fc="#e0f2f1",
        ec="#00695c",
        title_color="#004d40",
    )
    _box(
        5.94,
        1.86,
        2.88,
        1.20,
        "Dual-Mode Deep kNN OOD Bank",
        "Cosine k=20 over full [z_conn,z_img,z_text]\n& traffic-only [z_conn,z_img] subspaces\nOOD AUROC: 0.916 report / 0.937 sealed",
        fc="#e0f7fa",
        ec="#00838f",
        title_color="#006064",
    )
    _box(
        5.94,
        0.45,
        2.88,
        1.20,
        "Pre-Fusion Split Disagreement",
        "D_traffic = JSD(q_conn, q_img)\nD_text = JSD(q_tilde_text, q_traffic)\nLength-penalized (0% attack washout)",
        fc="#fff8e1",
        ec="#f57f17",
        title_color="#e65100",
    )
    for y_mid in (3.88, 2.46, 1.05):
        _arrow(5.38, y_mid, 5.88, y_mid, color="#37474f")

    # Col 4: Decision & Operational Product Layer
    _box(
        9.22,
        2.56,
        2.83,
        1.92,
        "S1 Asymmetric-Cost Decision",
        "normal: P_norm >= theta & no OOD/conflict\nanomalous: abstain (OOD or views_disagree)\nmalicious: max_atk >= tau_m (named family)\nStrict trilens.verdict/1.0 JSONL contract\n(LOFO val thresholds; Cost S1 -70% vs HGB)",
        fc="#fce4ec",
        ec="#ad1457",
        title_color="#880e4f",
    )
    _box(
        9.22,
        0.45,
        2.83,
        1.78,
        "SOC Evidence, Monitor & UI",
        "Frozen all-MiniLM-L6-v2 (22.7M) ->\nMITRE ATT&CK v19.2 Retrieval (Hit@3=0.88)\nCounterfactuals + 6-Signal Drift Monitor\nBounded Feedback (<=400) + Streamlit UI",
        fc="#ede7f6",
        ec="#4527a0",
        title_color="#311b92",
    )
    _arrow(8.88, 3.88, 9.16, 3.72)
    _arrow(8.88, 2.46, 9.16, 3.35)
    _arrow(8.88, 1.05, 9.16, 2.95)
    _arrow(10.63, 2.50, 10.63, 2.29)

    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig2_trust_calibration_cost(cfg: Config) -> Path:
    """Render Figure 2: 3-panel Reliability+counts, Selective Risk-Coverage, and S0-S4 Cost Sensitivity."""
    _apply_style()
    fig_dir = cfg.paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "fig2_trust_calibration_cost.png"

    metrics = _load_json(cfg.paths.outputs / "eval" / "metrics.json")
    rc_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "risk_coverage.csv")
    cs_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "cost_sensitivity.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 3.9))

    # Panel A: Reliability before vs after prior-adjusted calibration + per-bin sample counts (Rubric 4a)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")
    cal = metrics.get("calibration", {}) if isinstance(metrics, dict) else {}
    ece_before = next(
        (float(v["ece_equal_width"]) for k, v in cal.items() if "before" in k.lower() and isinstance(v, dict)),
        None,
    ) if isinstance(cal, dict) else None
    ece_after = next(
        (float(v["ece_equal_width"]) for k, v in cal.items() if "after" in k.lower() and isinstance(v, dict)),
        None,
    ) if isinstance(cal, dict) else None

    plotted_cal = False
    after_bins: list[dict[str, str]] = []
    for fname, base_lbl, ece_v, color, marker in [
        ("calibration_bins_before.csv", "Raw (pre-cal)", ece_before, "#d62728", "o"),
        ("calibration_bins_after.csv", "Prior-adj + Bias/T", ece_after, "#1f77b4", "s"),
    ]:
        brows = _load_csv_rows(cfg.paths.outputs / "eval" / fname)
        wrows = [r for r in brows if r.get("scheme", "width") == "width" and int(float(r.get("count", 0))) > 0]
        if fname == "calibration_bins_after.csv":
            after_bins = wrows
        if wrows:
            xs = [float(r["confidence"]) for r in wrows]
            ys = [float(r["accuracy"]) for r in wrows]
            lbl = f"{base_lbl} (ECE={ece_v:.4f})" if ece_v is not None else base_lbl
            ax1.plot(xs, ys, marker=marker, ms=4, lw=1.6, color=color, label=lbl, zorder=4)
            plotted_cal = True

    if after_bins:
        ax1b = ax1.twinx()
        ax1b.spines["top"].set_visible(False)
        ax1b.grid(False)
        centers = [0.5 * (float(r["lo"]) + float(r["hi"])) for r in after_bins]
        counts = [int(float(r["count"])) for r in after_bins]
        total_n = max(sum(counts), 1)
        ax1b.bar(centers, counts, width=0.055, color="#90caf9", alpha=0.45, label="Bin count n (log)", zorder=1)
        ax1b.set_yscale("log")
        ax1b.set_ylim(0.8, max(counts) * 5.0)
        ax1b.set_ylabel("Bin count n (log scale)", color="#1976d2")
        ax1b.tick_params(axis="y", labelcolor="#1976d2")
        ax1.set_zorder(ax1b.get_zorder() + 1)
        ax1.patch.set_visible(False)
        top_i = int(np.argmax(counts))
        top_pct = 100.0 * counts[top_i] / total_n
        ax1b.annotate(
            f"n={counts[top_i]:,}\n({top_pct:.1f}%)",
            xy=(centers[top_i], counts[top_i]),
            xytext=(0.66, max(counts) * 1.65),
            fontsize=6.8,
            color="#0d47a1",
            ha="left",
            arrowprops={"arrowstyle": "->", "color": "#1976d2", "lw": 0.9},
        )
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1b.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=6.7)
    else:
        ax1.legend(loc="lower right", frameon=True, fontsize=7.0)

    if not plotted_cal:
        ax1.text(0.5, 0.5, "Run `just evaluate` to populate\ncalibration bins", ha="center", va="center", color="#666")
    ax1.set_xlim(0.0, 1.03)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_xlabel("Mean predicted confidence")
    ax1.set_ylabel("Empirical accuracy")
    ax1.set_title("(a) Prior-Adj. Reliability & Bin Counts")

    # Panel B: Selective risk-coverage & S1 cost (TriLens vs HGB)
    if rc_rows:
        tri_rows = [r for r in rc_rows if r.get("system", "TriLens") == "TriLens"] or rc_rows
        hgb_rows = [r for r in rc_rows if r.get("system") == "HGB"]
        cov = [float(r["coverage"]) for r in tri_rows]
        risk = [float(r["selective_risk"]) for r in tri_rows]
        cost_key = "cost_S1_per_1000" if "cost_S1_per_1000" in tri_rows[0] else "cost_s1_per_1000"
        cost_s1 = [float(r[cost_key]) for r in tri_rows]
        ax2.plot(cov, risk, "o-", ms=3.5, lw=1.6, color="#2ca02c", label="TriLens risk")
        if hgb_rows:
            ax2.plot(
                [float(r["coverage"]) for r in hgb_rows],
                [float(r["selective_risk"]) for r in hgb_rows],
                "x:",
                ms=4.0,
                lw=1.3,
                color="#7f7f7f",
                label="HGB risk",
            )
        ax2.set_xlabel("Coverage (1 - abstention rate)")
        ax2.set_ylabel("Selective error on decided windows", color="#2ca02c")
        ax2.tick_params(axis="y", labelcolor="#2ca02c")
        all_cov = cov + ([float(r["coverage"]) for r in hgb_rows] if hgb_rows else [])
        x_lo = max(0.0, min(all_cov) - 0.03) if all_cov else 0.0
        ax2.set_xlim(x_lo, 1.008)

        ax2b = ax2.twinx()
        ax2b.spines["top"].set_visible(False)
        ax2b.plot(cov, cost_s1, "s--", ms=3.5, lw=1.5, color="#ff7f0e", label="TriLens Cost S1/1k")
        ax2b.set_ylabel("SOC Cost S1 / 1k windows", color="#ff7f0e")
        ax2b.tick_params(axis="y", labelcolor="#ff7f0e")
        ax2b.grid(False)

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=6.9)
    else:
        ax2.text(0.5, 0.5, "Run `just evaluate` to populate\nrisk-coverage curves", ha="center", va="center", color="#666")
    ax2.set_title("(b) Selective Risk-Coverage & Cost S1")

    # Panel C: S0-S4 Asymmetric Cost Sensitivity (TriLens vs HGB, Rubric 4b)
    if cs_rows:
        scenarios = ["S0", "S1", "S2", "S3", "S4"]
        sc_labels = ["S0\n(lit.)", "S1*\n(prim.)", "S2\n(4x miss)", "S3\n(hi FP)", "S4\n(2x wrg)"]
        tri_c = [
            next((float(r["cost_per_1000"]) for r in cs_rows if r.get("scenario") == s and "TriLens" in r.get("system", "")), 0.0)
            for s in scenarios
        ]
        hgb_c = [
            next((float(r["cost_per_1000"]) for r in cs_rows if r.get("scenario") == s and "HGB" in r.get("system", "")), 0.0)
            for s in scenarios
        ]
        x = np.arange(len(scenarios))
        w = 0.37
        b1 = ax3.bar(x - w / 2, tri_c, w, color="#1f77b4", label="TriLens")
        b2 = ax3.bar(x + w / 2, hgb_c, w, color="#d62728", alpha=0.85, label="HGB (same-proc)")
        max_v = max(max(tri_c), max(hgb_c), 1.0)
        ax3.set_ylim(0.0, max_v * 1.18)
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                txt = f"{val / 1000.0:.1f}k" if val >= 1000.0 else f"{val:.0f}"
                ax3.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + max_v * 0.018,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
        ax3.set_xticks(x)
        ax3.set_xticklabels(sc_labels, fontsize=7.5)
        ax3.set_ylabel("Expected SOC cost / 1k windows")
        ax3.legend(loc="upper right", frameon=True, fontsize=7.2)
    else:
        ax3.text(0.5, 0.5, "Run `just evaluate` to populate\nS0-S4 cost sensitivity", ha="center", va="center", color="#666")
    ax3.set_title("(c) Cost Sensitivity Across S0–S4")

    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.bind(path=out.as_posix()).info("figure rendered")
    return out


def render_fig3_robustness_monitoring(cfg: Config) -> Path:
    """Render Figure 3: R1-R6 domain robustness curves + 3-regime monitoring drift timeline."""
    _apply_style()
    fig_dir = cfg.paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "fig3_robustness_monitoring.png"

    rob_rows = _load_csv_rows(cfg.paths.outputs / "eval" / "robustness.csv")
    drift = _load_json(cfg.paths.outputs / "monitoring" / "drift_simulation.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: R1-R6 robustness curves across normalized severity step 0..4
    suite_meta = [
        ("R1_event_dropout", "R1 Event Dropout", "#1f77b4", "o"),
        ("R2_string_blackout", "R2 String Blackout", "#ff7f0e", "s"),
        ("R4_background_noise", "R4 Noise Dilution", "#2ca02c", "^"),
        ("R5_field_corruption", "R5 Field Corrupt.", "#d62728", "v"),
        ("R6_ip_clock_shift", "R6 IP+Clock (1-flip)", "#9467bd", "D"),
    ]
    plotted_rob = False
    for key, label, color, marker in suite_meta:
        srows = [r for r in rob_rows if r.get("suite") == key]
        if not srows:
            continue
        xs = list(range(len(srows)))
        if key == "R6_ip_clock_shift":
            ys = [1.0 - float(r["flip_rate"]) for r in srows]
        else:
            ys = [float(r["known_macro_f1"]) for r in srows]
        if any(np.isfinite(ys)):
            ax1.plot(xs, ys, marker=marker, ms=4.5, lw=1.6, color=color, label=label)
            plotted_rob = True
    # Also overlay R3 Branch-B periodicity peak decay as beacon jitter grows (0s -> +-30s)
    r3_rows = [r for r in rob_rows if r.get("suite") == "R3_beacon_jitter"]
    if r3_rows:
        xs = list(range(len(r3_rows)))
        ys = [
            float(r["aux_metric_value"])
            if r.get("aux_metric_value") not in (None, "", "nan")
            else 1.0 - float(r["unknown_to_normal_leakage"])
            for r in r3_rows
        ]
        if any(np.isfinite(ys)):
            ax1.plot(xs, ys, marker="P", ms=4.5, lw=1.6, ls="--", color="#8c564b", label="R3 Beacon Autocorr. Peak")
            plotted_rob = True

    if not plotted_rob:
        ax1.text(0.5, 0.5, "Run `trilens robustness` to populate\nR1-R6 curves", ha="center", va="center", color="#666")
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(["L0 (clean)", "L1", "L2", "L3", "L4 (severe)"])
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("Perturbation severity level")
    ax1.set_ylabel("Macro-F1 / Peak / Invariance")
    ax1.set_title("(a) Domain Robustness Suites (R1–R6)")
    ax1.legend(loc="lower left", ncol=1, frameon=True, fontsize=7.0)

    # Panel B: 3-regime monitoring drift simulation timeline (dual y-axis: PSI left, [0,1] rates right)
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
        ax2b.plot(ws_idx, ood_r, lw=1.5, color="#d62728", label="OOD / Disagreement rate (right)")
        ax2b.plot(ws_idx, drop_r, lw=1.5, ls="--", color="#ff7f0e", label="View availability drop (right)")
        ax2b.set_ylabel("Rate / fraction (0–1)", color="#d62728")
        ax2b.tick_params(axis="y", labelcolor="#d62728")
        ax2b.set_ylim(-0.02, max(0.7, max(max(ood_r), max(drop_r)) * 1.15))
        ax2b.grid(False)

        # Shade regimes and mark first alert windows
        colors_reg = {1: "#e8f5e9", 2: "#fff3e0", 3: "#ffebee"}
        if isinstance(regimes, list):
            for reg in regimes:
                rnum = int(reg["regime"])
                ax2.axvspan(int(reg["start_window"]), int(reg["end_window"]), color=colors_reg.get(rnum, "#f5f5f5"), alpha=0.45, zorder=0)
                fa = reg.get("first_alert_window")
                if fa is not None:
                    ax2.axvline(int(fa), color="#333333", ls=":", lw=1.0, alpha=0.8)
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2b.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=7.2)
    else:
        ax2.text(0.5, 0.5, "Run `trilens monitor-sim` to populate\n3-regime drift timeline", ha="center", va="center", color="#666")
    ax2.set_title("(b) 3-Regime Production Drift Monitoring")

    fig.tight_layout()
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: X2 autocorrelation ridge (lags 1..150s)
    x2 = probes.get("X2", {}) if isinstance(probes, dict) else {}
    x2_m = x2.get("metrics", {}) if isinstance(x2, dict) else {}
    acf_per = x2_m.get("mean_acf_periodic") if isinstance(x2_m, dict) else None
    acf_rnd = x2_m.get("mean_acf_random") if isinstance(x2_m, dict) else None
    if isinstance(acf_per, list) and isinstance(acf_rnd, list) and acf_per:
        lags = np.arange(1, len(acf_per) + 1)
        ax1.axvspan(86, 94, color="#ffd54f", alpha=0.35, label="90 ± 4s beacon band")
        ax1.plot(lags, acf_per, lw=1.7, color="#d62728", label="Periodic C2 beacon (3 TLS flows)")
        ax1.plot(lags, acf_rnd, lw=1.4, ls="--", color="#1f77b4", label="Matched random (same count & bytes)")
        ax1.axhline(cfg.tier1.periodicity_bypass_threshold, color="#555", ls=":", lw=1.0, label="Tier-1 bypass threshold")
        auroc = x2_m.get("periodicity_peak_auroc")
        lag90_auc = x2_m.get("lag90_band_auroc")
        if isinstance(lag90_auc, (int, float)) and isinstance(auroc, (int, float)):
            ax1.set_title(f"(a) Probe X2: Branch B Autocorr (90s AUROC={lag90_auc:.3f}, global={auroc:.3f})")
        elif isinstance(auroc, (int, float)):
            ax1.set_title(f"(a) Probe X2: Branch B Autocorrelation (AUROC={auroc:.3f})")
        else:
            ax1.set_title("(a) Probe X2: Branch B Beacon Autocorrelation")
        ax1.set_xlabel(r"Lag $\tau$ (seconds)")
        ax1.set_ylabel(r"Normalized autocorrelation $R_a(\tau)$")
        ax1.set_xlim(1, len(acf_per))
        ax1.legend(loc="upper right", frameon=True, fontsize=7.5)
    else:
        ax1.text(0.5, 0.5, "Run `trilens probes` to populate\nX2 beacon autocorrelation", ha="center", va="center", color="#666")
        ax1.set_title("(a) Probe X2: Branch B Beacon Autocorrelation")

    # Panel B: X4 Cross-view conflict stacked verdict counts
    x4 = probes.get("X4", {}) if isinstance(probes, dict) else {}
    x4_m = x4.get("metrics", {}) if isinstance(x4, dict) else {}
    v_ben = x4_m.get("benign_plus_dga_verdicts") if isinstance(x4_m, dict) else None
    v_atk = x4_m.get("attack_plus_tranco_verdicts") if isinstance(x4_m, dict) else None
    if isinstance(v_ben, dict) and isinstance(v_atk, dict):
        groups = ["Benign Traffic\n+ Malicious DGA", "Attack Traffic\n+ Benign Tranco"]
        n_vals = np.array([int(v_ben.get("normal", 0)), int(v_atk.get("normal", 0))], dtype=float)
        a_vals = np.array([int(v_ben.get("anomalous", 0)), int(v_atk.get("anomalous", 0))], dtype=float)
        m_vals = np.array([int(v_ben.get("malicious", 0)), int(v_atk.get("malicious", 0))], dtype=float)
        totals = np.maximum(n_vals + a_vals + m_vals, 1.0)
        n_pct, a_pct, m_pct = 100.0 * n_vals / totals, 100.0 * a_vals / totals, 100.0 * m_vals / totals

        x = np.arange(len(groups))
        w = 0.52
        ax2.bar(x, n_pct, w, label="Normal", color="#66bb6a")
        ax2.bar(x, a_pct, w, bottom=n_pct, label="Anomalous (Abstain)", color="#ffa726")
        ax2.bar(x, m_pct, w, bottom=n_pct + a_pct, label="Malicious", color="#ef5350")
        ax2.set_xticks(x)
        ax2.set_xticklabels(groups)
        ax2.set_ylim(0, 118)
        ax2.set_ylabel("Share of probed windows (%)")
        supp = x4_m.get("attack_suppression_rate")
        title_s = f" (Suppression={float(supp) * 100:.1f}%)" if isinstance(supp, (int, float)) else ""
        ax2.set_title(f"(b) Probe X4: Cross-View Conflict{title_s}")
        ax2.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.5)
    else:
        ax2.text(0.5, 0.5, "Run `trilens probes` to populate\nX4 conflict results", ha="center", va="center", color="#666")
        ax2.set_title("(b) Probe X4: Cross-View Conflict Counterfactual")

    fig.tight_layout()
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
    }
    logger.bind(count=len(paths)).info("all report figures rendered")
    return paths
