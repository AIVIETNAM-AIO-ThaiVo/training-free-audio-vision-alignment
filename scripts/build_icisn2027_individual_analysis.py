"""Build standalone Springer LNCS figures for H1, H2, and H3 in Result Analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "outputs" / "paper_metrics" / "icisn2027"
OUT_DIR = ROOT / "report" / "icisn2027" / "figures"

BLUE = "#1D5B9B"
VERMILION = "#C84B31"
SLATE = "#374151"
GRAY = "#6B7280"
BAND_GRAY = "#E5E7EB"
TEXT_BLACK = "#000000"


def configure_mpl() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "text.color": TEXT_BLACK,
            "axes.labelcolor": TEXT_BLACK,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.75,
            "xtick.color": TEXT_BLACK,
            "ytick.color": TEXT_BLACK,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "legend.fontsize": 7.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="-", linewidth=0.5, color="#CBD5E1", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def build_h1() -> None:
    h1_df = pd.read_csv(METRICS_DIR / "h1_calibration_summary.csv")
    f1 = h1_df[(h1_df["dataset"] == "Flickr-4000-Test") & (h1_df["regime"] == "Inductive_Cal")].sort_values("n_cal")
    oracle = h1_df[(h1_df["dataset"] == "Flickr-4000-Test") & (h1_df["regime"] == "Transductive_Oracle")].iloc[0]
    uncent = h1_df[(h1_df["dataset"] == "Flickr-4000-Test") & (h1_df["regime"] == "Uncentered_CSLS")].iloc[0]

    fig, ax = plt.subplots(figsize=(4.4, 2.45), dpi=300)
    style_axis(ax)

    x = f1["n_cal"].to_numpy(dtype=float)
    a2i_m, a2i_s = f1["a2i_map_mean"].to_numpy(float), f1["a2i_map_std"].to_numpy(float)
    i2a_m, i2a_s = f1["i2a_map_mean"].to_numpy(float), f1["i2a_map_std"].to_numpy(float)

    ax.axvspan(100, 250, color=BAND_GRAY, alpha=0.5, zorder=0)
    ax.fill_between(x, a2i_m - a2i_s, a2i_m + a2i_s, color=BLUE, alpha=0.14, lw=0, zorder=1)
    ax.fill_between(x, i2a_m - i2a_s, i2a_m + i2a_s, color=VERMILION, alpha=0.14, lw=0, zorder=1)

    oracle_avg = 0.5 * (float(oracle["a2i_map_mean"]) + float(oracle["i2a_map_mean"]))
    uncent_avg = 0.5 * (float(uncent["a2i_map_mean"]) + float(uncent["i2a_map_mean"]))
    ax.axhline(oracle_avg, color=SLATE, ls="--", lw=1.0, zorder=2)
    ax.axhline(uncent_avg, color=GRAY, ls=":", lw=1.1, zorder=2)

    ax.plot(x, a2i_m, color=BLUE, ls="-", marker="o", ms=4.2, lw=1.5, label="A2I (Inductive, 5-seed)", zorder=4)
    ax.plot(x, i2a_m, color=VERMILION, ls="-", marker="s", ms=4.0, lw=1.5, label="I2A (Inductive, 5-seed)", zorder=4)

    ax.text(24, 4.58, f"Transductive Oracle ({oracle['a2i_map_mean']:.2f}/{oracle['i2a_map_mean']:.2f}%)", fontsize=7.0, color=SLATE, ha="left", va="bottom", zorder=6)
    ax.text(1080, uncent_avg + 0.04, f"Uncentered ({uncent['a2i_map_mean']:.2f}%)", fontsize=7.0, color=GRAY, ha="right", va="bottom", zorder=6)
    ax.text(158, 3.62, "Saturates\n100–250", fontsize=7.0, color="#4B5563", ha="center", va="center", zorder=6)

    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 250, 500, 1000])
    ax.set_xticklabels(["25", "50", "100", "250", "500", "1k"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlim(20, 1250)
    ax.set_ylim(3.15, 4.86)
    ax.set_yticks([3.2, 3.6, 4.0, 4.4, 4.8])
    ax.set_xlabel(r"Disjoint calibration size $N_{\mathrm{cal}}$ (Flickr-4k)", labelpad=3)
    ax.set_ylabel("CSLS mAP (%)", labelpad=3)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#E5E7EB", bbox_to_anchor=(0.99, 0.17))

    fig.tight_layout(pad=0.5)
    fig.savefig(OUT_DIR / "fig_icisn_h1.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_icisn_h1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_h2() -> None:
    h2_df = pd.read_csv(METRICS_DIR / "h2_pca_sweep_csls.csv")
    ave = h2_df[h2_df["dataset"] == "AVE-4097"].sort_values("k")
    flk = h2_df[h2_df["dataset"] == "Flickr-5000"].sort_values("k")

    fig, ax = plt.subplots(figsize=(4.4, 2.45), dpi=300)
    style_axis(ax)

    ax.axvline(192, color=BLUE, ls=":", lw=1.0, alpha=0.75, zorder=2)
    ax.axvline(512, color=VERMILION, ls=":", lw=1.0, alpha=0.75, zorder=2)

    ax.plot(ave["k"], ave["csls_a2i_map"], color=BLUE, ls="-", marker="o", ms=4.0, lw=1.5, label="A2I (AVE)", zorder=4)
    ax.plot(ave["k"], ave["csls_i2a_map"], color=VERMILION, ls="-", marker="s", ms=3.8, lw=1.5, label="I2A (AVE)", zorder=4)
    ax.plot(flk["k"], flk["csls_a2i_map"], color=BLUE, ls="--", marker="^", ms=3.8, lw=1.25, alpha=0.85, label="A2I (Flickr-5k)", zorder=3)
    ax.plot(flk["k"], flk["csls_i2a_map"], color=VERMILION, ls="--", marker="D", ms=3.4, lw=1.25, alpha=0.85, label="I2A (Flickr-5k)", zorder=3)

    # Highlight operating points
    ave_192 = float(ave[ave["k"] == 192]["csls_a2i_map"].iloc[0])
    ave_512 = float(ave[ave["k"] == 512]["csls_i2a_map"].iloc[0])
    ax.scatter([192], [ave_192], facecolors="none", edgecolors=BLUE, s=55, linewidths=1.3, zorder=5)
    ax.scatter([512], [ave_512], facecolors="none", edgecolors=VERMILION, s=55, linewidths=1.3, zorder=5)

    ax.text(178, 4.30, "A2I $k$=192", fontsize=7.0, color=BLUE, ha="right", va="center", fontweight="bold", zorder=6)
    ax.text(490, 4.30, "I2A $k$=512", fontsize=7.0, color=VERMILION, ha="right", va="center", fontweight="bold", zorder=6)

    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256, 512])
    ax.set_xticklabels(["16", "32", "64", "128", "256", "512"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlim(13, 620)
    ax.set_ylim(1.25, 4.55)
    ax.set_yticks([1.5, 2.5, 3.5, 4.5])
    ax.set_xlabel(r"PCA subspace dimension $k$", labelpad=3)
    ax.set_ylabel("CSLS mAP (%)", labelpad=3)
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#E5E7EB", columnspacing=0.9, handlelength=1.8)

    fig.tight_layout(pad=0.5)
    fig.savefig(OUT_DIR / "fig_icisn_h2.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_icisn_h2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_h3() -> None:
    csls_df = pd.read_csv(METRICS_DIR / "h3_csls_sensitivity.csv")
    anc_df = pd.read_csv(METRICS_DIR / "h3_anchor_sample_efficiency.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.35), dpi=300)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.20, top=0.80, wspace=0.30)

    # Left panel: CSLS hubness skewness across K
    style_axis(ax1)
    ave_c = csls_df[csls_df["dataset"] == "AVE-4097"].sort_values("k_csls")
    flk_c = csls_df[csls_df["dataset"] == "Flickr-5000"].sort_values("k_csls")
    xk = np.arange(len(ave_c))
    k_labels = ["0\n(Cos)", "5", "10", "20", "50"]

    ax1.axvline(2, color=SLATE, ls=":", lw=0.9, alpha=0.7, zorder=1)
    ax1.plot(xk, ave_c["hub_skew_a2i"], color=BLUE, ls="-", marker="o", ms=3.8, lw=1.4, zorder=4)
    ax1.plot(xk, ave_c["hub_skew_i2a"], color=VERMILION, ls="-", marker="s", ms=3.6, lw=1.4, zorder=4)
    ax1.plot(xk, flk_c["hub_skew_a2i"], color=BLUE, ls="--", marker="^", ms=3.6, lw=1.2, alpha=0.85, zorder=3)
    ax1.plot(xk, flk_c["hub_skew_i2a"], color=VERMILION, ls="--", marker="D", ms=3.2, lw=1.2, alpha=0.85, zorder=3)
    ax1.text(2.12, 4.75, "Selected\n$K=10$", fontsize=6.6, color=SLATE, ha="left", va="top", zorder=6)
    ax1.set_xticks(xk)
    ax1.set_xticklabels(k_labels)
    ax1.set_ylim(1.4, 5.2)
    ax1.set_yticks([2.0, 3.0, 4.0, 5.0])
    ax1.set_xlabel(r"CSLS neighborhood $K$", labelpad=3)
    ax1.set_ylabel(r"Top-10 Hubness Skewness ($\downarrow$)", labelpad=3)
    ax1.set_title("(a) Hubness Suppression", pad=5)

    # Right panel: Anchor sample efficiency N
    style_axis(ax2)
    ave_a = anc_df[anc_df["dataset"] == "AVE-4097"].sort_values("n_anchors")
    flk_a = anc_df[anc_df["dataset"] == "Flickr-5000"].sort_values("n_anchors")
    ax2.axvspan(2000, 4000, color=BAND_GRAY, alpha=0.5, zorder=0)

    for df_sub, ls, m_a2i, m_i2a, lw, alpha in [
        (ave_a, "-", "o", "s", 1.4, 1.0),
        (flk_a, "--", "^", "D", 1.2, 0.85),
    ]:
        xn = df_sub["n_anchors"].to_numpy(float)
        a_m, a_s = df_sub["a2i_map_mean"].to_numpy(float), df_sub["a2i_map_std"].fillna(0).to_numpy(float)
        i_m, i_s = df_sub["i2a_map_mean"].to_numpy(float), df_sub["i2a_map_std"].fillna(0).to_numpy(float)
        ax2.fill_between(xn, a_m - a_s, a_m + a_s, color=BLUE, alpha=0.12, lw=0, zorder=1)
        ax2.fill_between(xn, i_m - i_s, i_m + i_s, color=VERMILION, alpha=0.12, lw=0, zorder=1)
        ax2.plot(xn, a_m, color=BLUE, ls=ls, marker=m_a2i, ms=3.6, lw=lw, alpha=alpha, zorder=4)
        ax2.plot(xn, i_m, color=VERMILION, ls=ls, marker=m_i2a, ms=3.4, lw=lw, alpha=alpha, zorder=4)

    ax2.text(2830, 1.50, "Saturates\n2k–4k", fontsize=6.6, color="#4B5563", ha="center", va="bottom", zorder=6)
    ax2.set_xscale("log")
    ax2.set_xticks([100, 500, 2000, 10000])
    ax2.set_xticklabels(["100", "500", "2k", "10k"])
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.set_xlim(80, 13000)
    ax2.set_ylim(1.25, 4.50)
    ax2.set_yticks([1.5, 2.5, 3.5, 4.5])
    ax2.set_xlabel(r"Text anchors $N$", labelpad=3)
    ax2.set_ylabel("CSLS mAP (%)", labelpad=3)
    ax2.set_title("(b) Anchor Sample Efficiency", pad=5)

    handles = [
        Line2D([0], [0], color=BLUE, lw=1.4, ls="-", marker="o", ms=3.6, label="A2I (AVE)"),
        Line2D([0], [0], color=VERMILION, lw=1.4, ls="-", marker="s", ms=3.4, label="I2A (AVE)"),
        Line2D([0], [0], color=BLUE, lw=1.2, ls="--", marker="^", ms=3.4, label="A2I (Flickr-5k)"),
        Line2D([0], [0], color=VERMILION, lw=1.2, ls="--", marker="D", ms=3.1, label="I2A (Flickr-5k)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=4, frameon=False, columnspacing=1.1, handlelength=1.8)

    fig.savefig(OUT_DIR / "fig_icisn_h3.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_icisn_h3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_mpl()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_h1()
    build_h2()
    build_h3()
    print("Saved fig_icisn_h1, fig_icisn_h2, fig_icisn_h3 to", OUT_DIR)


if __name__ == "__main__":
    main()
