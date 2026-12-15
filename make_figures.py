"""Generate publication-quality figures for EASE-Align from ./results/*.csv.

Produces 4 figures (both vector .pdf and 300-DPI .png = 8 files) in ./figures/:
  1. fig1_accuracy_vs_divergence.{pdf,png}  - Exp 1 Recall@1 vs divergence d (95% Wilson CI)
  2. fig2_high_vs_low_confidence.{pdf,png}  - Exp 2 grouped bars (Recall@1 & mean_aln_len_ratio)
  3. fig3_runtime_vs_sensitivity.{pdf,png}  - Exp 3 Pareto scatter (runtime vs blurry Recall@1, area ~ 3Gb RAM)
  4. fig4_evalue_calibration.{pdf,png}      - Exp 4 log-log E-value calibration (all & HighGC_LowH/LowGC_HighH)

Uses Okabe-Ito colorblind-safe palette, clean sans-serif typography (>= 8 pt),
and tight bounding boxes with zero Matplotlib warnings.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

# ---------------------------------------------------------------------------
# Okabe-Ito Colorblind-Safe Palette & Global Style
# ---------------------------------------------------------------------------
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_ORANGE = "#E69F00"
OI_GREEN = "#009E73"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_SLATE = "#4D4D4D"

METHOD_STYLE: dict[str, dict[str, Any]] = {
    "ease": {
        "label": "EASE-Align",
        "color": OI_BLUE,
        "marker": "o",
        "ls": "-",
        "zorder": 5,
    },
    "map_blast": {
        "label": "MAP-BLAST",
        "color": OI_VERMILION,
        "marker": "s",
        "ls": "--",
        "zorder": 4,
    },
    "expscore": {
        "label": "ExpScore (GNUMAP)",
        "color": OI_ORANGE,
        "marker": "^",
        "ls": "-.",
        "zorder": 3,
    },
    "naive_prob": {
        "label": "Naive Prob (cap 64)",
        "color": OI_GREEN,
        "marker": "D",
        "ls": ":",
        "zorder": 4,
    },
}

METHOD_ORDER: tuple[str, ...] = ("ease", "map_blast", "expscore", "naive_prob")


def configure_style() -> None:
    """Apply clean publication typography and vector-export rcParams."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CCCCCC",
            "pdf.fonttype": 42,  # TrueType embedding in PDF
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#D9D9D9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )


def wilson_ci_95(p: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return asymmetric (lower_err, upper_err) for 95% Wilson score CI."""
    z = 1.959963984540054
    p_arr = np.asarray(p, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    z2 = z * z
    denom = 1.0 + z2 / n_arr
    center = (p_arr + z2 / (2.0 * n_arr)) / denom
    half = (z / denom) * np.sqrt((p_arr * (1.0 - p_arr)) / n_arr + z2 / (4.0 * n_arr * n_arr))
    lo = np.clip(center - half, 0.0, 1.0)
    hi = np.clip(center + half, 0.0, 1.0)
    return np.maximum(0.0, p_arr - lo), np.maximum(0.0, hi - p_arr)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Exp 1 Recall@1 vs Divergence d (95% Wilson CI + +19 pp Annotation)
# ---------------------------------------------------------------------------
def make_fig1(results_rows: list[dict[str, str]], out_dir: Path) -> None:
    exp1 = [r for r in results_rows if r["experiment"] == "exp1_divergence"]
    divergences = [0.05, 0.15, 0.25, 0.35]
    dodges = {"ease": -0.0045, "map_blast": -0.0015, "expscore": 0.0015, "naive_prob": 0.0045}

    fig, ax = plt.subplots(figsize=(6.6, 4.4))

    ease_035 = 0.0
    map_035 = 0.0

    for method in METHOD_ORDER:
        st = METHOD_STYLE[method]
        sub = {float(r["divergence"]): r for r in exp1 if r["method"] == method}
        xs = np.array([d + dodges[method] for d in divergences], dtype=np.float64)
        ys = np.array([float(sub[d]["recall_at_1"]) for d in divergences], dtype=np.float64)
        ns = np.array([int(sub[d]["n_queries"]) for d in divergences], dtype=np.float64)
        mean_ms = float(np.mean([float(sub[d]["mean_runtime_ms"]) for d in divergences]))
        lo_err, hi_err = wilson_ci_95(ys, ns)

        if method == "ease":
            ease_035 = ys[-1]
        elif method == "map_blast":
            map_035 = ys[-1]

        ax.errorbar(
            xs,
            ys,
            yerr=[lo_err, hi_err],
            label=f"{st['label']} ({mean_ms:.1f} ms/q)",
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=2.0,
            markersize=6.2,
            capsize=3.2,
            elinewidth=1.15,
            zorder=st["zorder"],
        )

    # Annotate the +19 pp EASE vs MAP-BLAST gap at d = 0.35
    gap_pp = (ease_035 - map_035) * 100.0
    x_bracket = 0.368
    ax.annotate(
        "",
        xy=(x_bracket, ease_035),
        xytext=(x_bracket, map_035),
        arrowprops=dict(arrowstyle="<->", color=OI_BLUE, lw=1.6, shrinkA=0, shrinkB=0),
        zorder=6,
    )
    ax.plot([0.35 + dodges["ease"], x_bracket], [ease_035, ease_035], color=OI_BLUE, ls=":", lw=0.9)
    ax.plot([0.35 + dodges["map_blast"], x_bracket], [map_035, map_035], color=OI_VERMILION, ls=":", lw=0.9)
    ax.text(
        x_bracket + 0.007,
        0.5 * (ease_035 + map_035),
        f"+{gap_pp:.0f} pp\nEASE vs.\nMAP-BLAST",
        color=OI_BLUE,
        fontsize=8.6,
        fontweight="bold",
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F9FC", edgecolor=OI_BLUE, lw=0.8),
    )

    ax.set_xticks(divergences)
    ax.set_xticklabels([f"{d:.2f}" for d in divergences])
    ax.set_xlim(0.025, 0.435)
    ax.set_ylim(0.28, 1.045)
    ax.set_xlabel("Evolutionary Divergence (K2P Distance $d$)")
    ax.set_ylabel("Top-1 Alignment Accuracy (Recall@1)")
    ax.set_title("Alignment Sensitivity Across Evolutionary Divergence (Exp 1, $N=200$)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=True)

    save_fig(fig, out_dir, "fig1_accuracy_vs_divergence")


# ---------------------------------------------------------------------------
# Figure 2: Exp 2 Two-Panel Grouped Bars (Recall@1 & mean_aln_len_ratio)
# ---------------------------------------------------------------------------
def make_fig2(results_rows: list[dict[str, str]], out_dir: Path) -> None:
    exp2 = [r for r in results_rows if r["experiment"] == "exp2_uncertainty"]
    strata = ("crisp", "moderate", "blurry")
    strata_labels = ("Crisp\n(Low $H$)", "Moderate\n($0.10 \\leq \\bar{H} < 0.35$)", "Blurry\n($\\bar{H} \\geq 0.35$)")

    x = np.arange(len(strata), dtype=np.float64)
    width = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    fig.subplots_adjust(wspace=0.25, top=0.82)

    bar_handles = []
    expscore_blurry_x = 0.0
    expscore_blurry_y = 0.0
    ease_blurry_y = 0.0

    for idx, method in enumerate(METHOD_ORDER):
        st = METHOD_STYLE[method]
        sub = {r["stratum"]: r for r in exp2 if r["method"] == method}
        recalls = np.array([float(sub[s]["recall_at_1"]) for s in strata], dtype=np.float64)
        ns = np.array([int(sub[s]["n_queries"]) for s in strata], dtype=np.float64)
        ratios = np.array([float(sub[s]["mean_aln_len_ratio"]) for s in strata], dtype=np.float64)
        lo_err, hi_err = wilson_ci_95(recalls, ns)

        pos = x + offsets[idx]

        # Panel (a): Recall@1 with 95% Wilson CI
        bars = ax1.bar(
            pos,
            recalls,
            width=width * 0.92,
            color=st["color"],
            edgecolor="#222222",
            linewidth=0.55,
            label=st["label"],
            zorder=3,
        )
        bar_handles.append(bars)
        ax1.errorbar(
            pos,
            recalls,
            yerr=[lo_err, hi_err],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.0,
            capsize=2.6,
            zorder=4,
        )

        # Panel (b): mean_aln_len_ratio
        ax2.bar(
            pos,
            ratios,
            width=width * 0.92,
            color=st["color"],
            edgecolor="#222222",
            linewidth=0.55,
            zorder=3,
        )

        if method == "expscore":
            expscore_blurry_x = float(pos[2])
            expscore_blurry_y = float(ratios[2])
        elif method == "ease":
            ease_blurry_y = float(ratios[2])

    # Panel (a) formatting
    ax1.set_xticks(x)
    ax1.set_xticklabels(strata_labels)
    ax1.set_ylim(0.65, 1.055)
    ax1.set_ylabel("Top-1 Alignment Accuracy (Recall@1)")
    ax1.set_title("(a) Recall@1 by Uncertainty Stratum ($d=0.20$)")
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)

    # Panel (b) formatting (zoomed y-axis 0.80-1.01 per prompt)
    ax2.set_xticks(x)
    ax2.set_xticklabels(strata_labels)
    ax2.set_ylim(0.80, 1.01)
    ax2.set_xlim(-0.55, 2.58)
    ax2.set_ylabel("Mean Alignment Length Ratio (Correct Hits)")
    ax2.set_title("(b) Alignment Span Preservation (Zoomed 0.80–1.01)")
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)

    # Annotate ExpScore truncation drop at blurry (0.896 vs EASE 0.976) cleanly
    ax2.text(
        expscore_blurry_x,
        expscore_blurry_y + 0.004,
        f"{expscore_blurry_y:.3f}",
        ha="center",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color="#8A4B00",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85),
        zorder=6,
    )
    drop_pp = (ease_blurry_y - expscore_blurry_y) * 100.0
    ax2.annotate(
        f"ExpScore truncation\n(-{drop_pp:.1f} pp vs. EASE)",
        xy=(expscore_blurry_x, expscore_blurry_y - 0.015),
        xytext=(1.18, 0.832),
        fontsize=8.1,
        fontweight="bold",
        color="#8A4B00",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8EB", edgecolor=OI_ORANGE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#8A4B00", lw=1.25, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )

    # Shared horizontal legend centered at top
    fig.legend(
        handles=bar_handles,
        labels=[METHOD_STYLE[m]["label"] for m in METHOD_ORDER],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=True,
    )

    save_fig(fig, out_dir, "fig2_high_vs_low_confidence")


# ---------------------------------------------------------------------------
# Figure 3: Exp 3 Pareto Scatter (Runtime vs Blurry Recall@1, Area ~ 3Gb RAM)
# ---------------------------------------------------------------------------
def make_fig3(ablation_rows: list[dict[str, str]], out_dir: Path) -> None:
    blurry = {r["variant"]: r for r in ablation_rows if r["stratum"] == "blurry"}

    variant_meta: dict[str, dict[str, Any]] = {
        "K1_map_only": {
            "name": "K=1 MAP-only",
            "color": OI_SKY,
            "marker": "o",
            "xytext": (1.22, 0.722),
            "ha": "left",
        },
        "K2_expand": {
            "name": "K=2 Expand",
            "color": OI_GREEN,
            "marker": "o",
            "xytext": (2.10, 0.736),
            "ha": "left",
        },
        "r1_single_mask": {
            "name": "Single Mask (M0)",
            "color": OI_PURPLE,
            "marker": "s",
            "xytext": (2.15, 0.694),
            "ha": "left",
        },
        "expscore_ablation": {
            "name": "ExpScore Ablation",
            "color": OI_ORANGE,
            "marker": "^",
            "xytext": (1.26, 0.855),
            "ha": "left",
        },
        "random_mask_route": {
            "name": "Random Routing",
            "color": OI_VERMILION,
            "marker": "D",
            "xytext": (3.18, 0.752),
            "ha": "left",
        },
        "full_ease": {
            "name": "Full EASE (Default)",
            "color": OI_BLUE,
            "marker": "o",
            "xytext": (3.02, 0.836),
            "ha": "left",
        },
        "no_softmask": {
            "name": "No Soft-Masking",
            "color": OI_SLATE,
            "marker": "o",
            "xytext": (4.42, 0.905),
            "ha": "right",
        },
    }

    pareto_seq = ("K1_map_only", "K2_expand", "full_ease", "no_softmask")
    area_scale = 26.0  # pt^2 per projected GB

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    # Draw dashed Pareto frontier first (under markers)
    px = [float(blurry[v]["mean_runtime_ms"]) for v in pareto_seq]
    py = [float(blurry[v]["recall_at_1"]) for v in pareto_seq]
    (pareto_line,) = ax.plot(
        px,
        py,
        color=OI_BLUE,
        linestyle="--",
        linewidth=1.7,
        alpha=0.85,
        label="Pareto Frontier (K=1 → K=2 → Full EASE → No Soft-Mask)",
        zorder=2,
    )

    # Scatter all 7 variants
    for v_key, meta in variant_meta.items():
        row = blurry[v_key]
        x_val = float(row["mean_runtime_ms"])
        y_val = float(row["recall_at_1"])
        gb = float(row["projected_3gb_gb"])
        is_full = v_key == "full_ease"

        ax.scatter(
            [x_val],
            [y_val],
            s=gb * area_scale,
            color=meta["color"],
            marker=meta["marker"],
            edgecolor="#111111",
            linewidth=2.0 if is_full else 1.0,
            alpha=0.90,
            zorder=5 if is_full else 4,
        )

        lbl = f"{meta['name']}\n({gb:.1f} GB @ 3 Gb)"
        ax.annotate(
            lbl,
            xy=(x_val, y_val),
            xytext=meta["xytext"],
            fontsize=8.2,
            fontweight="bold" if is_full else "normal",
            color=OI_BLUE if is_full else "#222222",
            ha=meta["ha"],
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#F4F9FC" if is_full else "#FFFFFF",
                edgecolor=OI_BLUE if is_full else "#CCCCCC",
                lw=0.9 if is_full else 0.65,
                alpha=0.95,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color="#666666",
                lw=0.85,
                shrinkA=2,
                shrinkB=7,
            ),
            zorder=6,
        )

    # Separate clean legends: Pareto line (top-left) and marker area (bottom-right)
    leg_pareto = ax.legend(handles=[pareto_line], loc="upper left", frameon=True, fontsize=8.3)
    ax.add_artist(leg_pareto)

    size_refs = [8, 12, 25]
    size_handles = [
        ax.scatter(
            [],
            [],
            s=g * area_scale,
            color="#DDDDDD",
            edgecolor="#333333",
            linewidth=0.9,
            label=f"{g} GB",
        )
        for g in size_refs
    ]
    ax.legend(
        handles=size_handles,
        title="Marker Area ∝\nProjected 3 Gb Index",
        title_fontsize=8.2,
        fontsize=8.2,
        loc="lower right",
        labelspacing=1.25,
        borderpad=0.7,
        frameon=True,
    )

    ax.set_xlim(1.12, 5.55)
    ax.set_ylim(0.672, 0.985)
    ax.set_xlabel("Mean Runtime per Query (ms)")
    ax.set_ylabel("Blurry-Stratum Recall@1 ($d=0.20, N=200$)")
    ax.set_title("Speed–Sensitivity–Memory Pareto Trade-off Across Ablations (Exp 3)")
    ax.grid(True)
    ax.set_axisbelow(True)

    save_fig(fig, out_dir, "fig3_runtime_vs_sensitivity")


# ---------------------------------------------------------------------------
# Figure 4: Exp 4 Two-Panel Log-Log E-Value Calibration
# ---------------------------------------------------------------------------
def make_fig4(evalue_rows: list[dict[str, str]], out_dir: Path) -> None:
    models = (
        ("ease_stratified_leff", "EASE Stratified ($L_{\\mathrm{eff}}$)", OI_BLUE, "o"),
        ("unstratified_rawL", "Unstratified (Raw $L$)", OI_VERMILION, "s"),
        ("expscore_rawL", "ExpScore (Raw $L$)", OI_ORANGE, "^"),
    )
    ranks = np.array([1, 5, 10, 25, 50, 100], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7))
    fig.subplots_adjust(wspace=0.26, top=0.80)

    x_line = np.logspace(-0.08, 2.08, 200)

    band_patch = None
    ideal_line = None
    for ax in (ax1, ax2):
        band_patch = ax.fill_between(
            x_line,
            x_line / 2.0,
            x_line * 2.0,
            color="#BDBDBD",
            alpha=0.24,
            zorder=1,
            label="2× Calibration Band",
        )
        (ideal_line,) = ax.plot(
            x_line,
            x_line,
            color="#222222",
            linestyle="--",
            linewidth=1.35,
            zorder=2,
            label="Ideal ($y = x$)",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ranks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(int(r)) for r in ranks]))
        ax.minorticks_off()
        ax.set_xlim(0.82, 125.0)
        ax.grid(True, which="major")
        ax.set_axisbelow(True)
        ax.set_xlabel("Observed False Positives (Rank)")

    # Panel (a): Full Database ("all")
    for m_key, m_label, color, marker in models:
        sub = sorted(
            [r for r in evalue_rows if r["stratum"] == "all" and r["model"] == m_key],
            key=lambda r: int(r["rank"]),
        )
        xs = np.array([float(r["observed_fp"]) for r in sub])
        ys = np.array([float(r["expected_fp"]) for r in sub])
        ax1.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=2.0,
            markersize=6.2,
            label=m_label,
            zorder=4 if m_key == "ease_stratified_leff" else 3,
        )

    ax1.set_ylim(4e-4, 3e2)
    ax1.set_ylabel("Expected False Positives ($N \\times E$-value)")
    ax1.set_title("(a) Full Database Mixture (all, $N=500$)", fontsize=10.0)
    ax1.legend(handles=[ideal_line, band_patch], loc="lower right", fontsize=8.2, frameon=True)

    # Panel (b): Stratified comparison (HighGC_LowH vs LowGC_HighH)
    stratum_styles = (
        ("HighGC_LowH", "-", True),
        ("LowGC_HighH", "--", False),
    )
    for m_key, _m_label, color, marker in models:
        for s_name, ls, filled in stratum_styles:
            sub = sorted(
                [r for r in evalue_rows if r["stratum"] == s_name and r["model"] == m_key],
                key=lambda r: int(r["rank"]),
            )
            xs = np.array([float(r["observed_fp"]) for r in sub])
            ys = np.array([float(r["expected_fp"]) for r in sub])
            ax2.plot(
                xs,
                ys,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=1.85,
                markersize=6.0,
                markerfacecolor=color if filled else "white",
                markeredgewidth=1.4,
                zorder=5 if m_key == "ease_stratified_leff" else 3,
            )

    ax2.set_ylim(5e-5, 3e2)
    ax2.set_ylabel("Expected False Positives ($N \\times E$-value)")
    ax2.set_title("(b) Stratified Subsets (HighGC_LowH vs. LowGC_HighH)", fontsize=10.0)

    # Compact two-row legend in Panel (b): stratum line styles
    strat_handles = [
        Line2D([0], [0], color="#222222", ls="-", marker="o", mfc="#222222", ms=5.5, lw=1.7, label="HighGC_LowH (solid, filled)"),
        Line2D([0], [0], color="#222222", ls="--", marker="o", mfc="white", mew=1.4, ms=5.5, lw=1.7, label="LowGC_HighH (dashed, open)"),
        Line2D([0], [0], color="#222222", ls="--", lw=1.35, label="Ideal ($y = x$) + 2× band"),
    ]
    ax2.legend(handles=strat_handles, loc="lower right", fontsize=8.0, frameon=True)

    # Shared model color legend across top of figure
    top_handles = [
        Line2D([0], [0], color=color, marker=marker, ls="-", lw=2.0, ms=6.0, label=lbl)
        for _k, lbl, color, marker in models
    ]
    fig.legend(
        handles=top_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=3,
        frameon=True,
        fontsize=8.8,
    )

    save_fig(fig, out_dir, "fig4_evalue_calibration")


def main() -> None:
    configure_style()
    results_dir = Path("results")
    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    results_rows = load_csv(results_dir / "results_summary.csv")
    ablation_rows = load_csv(results_dir / "ablation.csv")
    evalue_rows = load_csv(results_dir / "evalue_cal.csv")

    make_fig1(results_rows, figures_dir)
    make_fig2(results_rows, figures_dir)
    make_fig3(ablation_rows, figures_dir)
    make_fig4(evalue_rows, figures_dir)

    expected = [
        "fig1_accuracy_vs_divergence.pdf",
        "fig1_accuracy_vs_divergence.png",
        "fig2_high_vs_low_confidence.pdf",
        "fig2_high_vs_low_confidence.png",
        "fig3_runtime_vs_sensitivity.pdf",
        "fig3_runtime_vs_sensitivity.png",
        "fig4_evalue_calibration.pdf",
        "fig4_evalue_calibration.png",
    ]
    print("Generated figures in ./figures/:")
    for name in expected:
        p = figures_dir / name
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty figure: {p}"
        print(f"  {name:40s} {p.stat().st_size:>10,d} bytes")


if __name__ == "__main__":
    main()
