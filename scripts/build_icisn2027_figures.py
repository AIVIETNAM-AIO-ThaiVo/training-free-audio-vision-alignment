"""Build publication-grade Springer LNCS figures for the ICISN 2027 Experiments section.

Generates:
  1. report/icisn2027/figures/fig_icisn_analysis.{pdf,png}
     1x3 horizontal multi-panel quantitative analysis (Inductive Calibration,
     Hubness Suppression, and PCA: Cosine vs. CSLS).
  2. report/icisn2027/figures/fig_icisn_qualitative.{pdf,png}
     3x3 simplified qualitative Audio-to-Image (A2I) top-3 retrieval grid
     (2 AVE queries + 1 Flickr-SoundNet query).

All data are read directly from verified CSV/JSON artifacts in outputs/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Polygon, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "outputs" / "paper_metrics" / "icisn2027"
QUAL_DIR = ROOT / "outputs" / "qualitative_media" / "icisn_top3"
OUT_DIR = ROOT / "report" / "icisn2027" / "figures"

# Colorblind-safe publication palette (crisp #000000 text, white background)
BLUE = "#1D5B9B"       # A2I
VERMILION = "#C84B31"  # I2A
SLATE = "#374151"      # Transductive Oracle
GRAY = "#6B7280"       # Uncentered baseline
LIGHT_GRAY = "#D1D5DB"
BAND_GRAY = "#E5E7EB"
GT_GREEN = "#2E6F4E"   # Rank-1 Ground Truth border
TEXT_BLACK = "#000000"


def configure_matplotlib() -> None:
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
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.labelsize": 8.4,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "legend.fontsize": 7.4,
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


def build_figure_1_analysis() -> None:
    """Build 1x3 horizontal multi-panel figure: Cosine Calibration, Per-PC Anchor Alignment, and Cosine PCA Sweep."""
    cal_df = pd.read_csv(METRICS_DIR / "v3_rulec_calibration_cosine.csv")
    pc_df = pd.read_csv(METRICS_DIR / "v3_per_pc_corr.csv")
    pca_df = pd.read_csv(METRICS_DIR / "v3_pca_cosine_sweep.csv")

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.72), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.73, wspace=0.35)

    # ------------------------------------------------------------------
    # Panel (a): Inductive Calibration (N_cal) on Flickr-4k (Cosine, Rule-C)
    # ------------------------------------------------------------------
    ax = axes[0]
    style_axis(ax)

    f1 = cal_df[(cal_df["dataset"] == "Flickr-4000-Test") & (cal_df["regime"] == "Inductive_Cal_Cosine")].sort_values("n_cal")
    oracle = cal_df[(cal_df["dataset"] == "Flickr-4000-Test") & (cal_df["regime"] == "Transductive_Oracle_Cosine")].iloc[0]
    cross = cal_df[(cal_df["dataset"] == "Flickr-4000-Test") & (cal_df["regime"] == "CrossDomain_AVE_Cosine")].iloc[0]
    uncent = cal_df[(cal_df["dataset"] == "Flickr-4000-Test") & (cal_df["regime"] == "Uncentered_Cosine")].iloc[0]

    x = f1["n_cal"].to_numpy(dtype=float)
    a2i_m = f1["a2i_map_mean"].to_numpy(dtype=float)
    a2i_s = f1["a2i_map_std"].to_numpy(dtype=float)
    i2a_m = f1["i2a_map_mean"].to_numpy(dtype=float)
    i2a_s = f1["i2a_map_std"].to_numpy(dtype=float)

    ax.fill_between(x, a2i_m - a2i_s, a2i_m + a2i_s, color=BLUE, alpha=0.13, linewidth=0, zorder=1)
    ax.fill_between(x, i2a_m - i2a_s, i2a_m + i2a_s, color=VERMILION, alpha=0.13, linewidth=0, zorder=1)

    oracle_a2i = float(oracle["a2i_map_mean"])
    oracle_i2a = float(oracle["i2a_map_mean"])
    cross_a2i = float(cross["a2i_map_mean"])
    cross_i2a = float(cross["i2a_map_mean"])
    cross_avg = 0.5 * (cross_a2i + cross_i2a)
    uncent_a2i = float(uncent["a2i_map_mean"])
    uncent_i2a = float(uncent["i2a_map_mean"])
    uncent_avg = 0.5 * (uncent_a2i + uncent_i2a)

    ax.axhline(oracle_a2i, color=BLUE, linestyle="--", linewidth=0.85, alpha=0.65, zorder=2)
    ax.axhline(oracle_i2a, color=VERMILION, linestyle="--", linewidth=0.85, alpha=0.65, zorder=2)
    ax.axhline(cross_avg, color=SLATE, linestyle="-.", linewidth=0.9, alpha=0.85, zorder=2)
    ax.axhline(uncent_avg, color=GRAY, linestyle=":", linewidth=1.05, zorder=2)

    ax.plot(
        x, a2i_m, color=BLUE, linestyle="-", marker="^", markersize=3.5,
        markerfacecolor="white", markeredgewidth=0.95, linewidth=1.35, zorder=4,
    )
    ax.plot(
        x, i2a_m, color=VERMILION, linestyle="-", marker="^", markersize=3.5,
        markerfacecolor="white", markeredgewidth=0.95, linewidth=1.35, zorder=4,
    )

    ax.text(
        22, 4.42, f"Oracle ({oracle_a2i:.2f}/{oracle_i2a:.2f}%)",
        fontsize=6.0, color=SLATE, ha="left", va="bottom", zorder=6,
    )
    ax.text(
        1180, cross_avg - 0.06, f"Cross-dom. ({cross_a2i:.2f}/{cross_i2a:.2f}%)",
        fontsize=5.9, color=SLATE, ha="right", va="top", zorder=6,
    )
    ax.text(
        1180, uncent_avg + 0.05, f"Uncent. ({uncent_a2i:.2f}/{uncent_i2a:.2f}%)",
        fontsize=5.9, color=GRAY, ha="right", va="bottom", zorder=6,
    )

    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 250, 500, 1000])
    ax.set_xticklabels(["25", "50", "100", "250", "500", "1k"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlim(19, 1300)
    ax.set_ylim(2.35, 4.68)
    ax.set_yticks([2.5, 3.0, 3.5, 4.0, 4.5])
    ax.set_xlabel(r"Calibration size $N_{\mathrm{cal}}$ (Flickr-4k)", labelpad=3)
    ax.set_ylabel(r"Cosine mAP (%, $\uparrow$)", labelpad=2)
    ax.set_title("(a) Inductive Calibration", pad=7)

    # ------------------------------------------------------------------
    # Panel (b): Per-PC Anchor Alignment (5-Fold CV Pearson r_j)
    # ------------------------------------------------------------------
    ax = axes[1]
    style_axis(ax)

    j = pc_df["pc_index"].to_numpy(dtype=float)
    a2i_raw = pc_df["cv5_a2i_tgt_clip_r_mean"].to_numpy(dtype=float)
    i2a_raw = pc_df["cv5_i2a_tgt_clap_r_mean"].to_numpy(dtype=float)
    a2i_roll = pc_df["roll16_cv5_a2i_r"].to_numpy(dtype=float)
    i2a_roll = pc_df["roll16_cv5_i2a_r"].to_numpy(dtype=float)

    ax.axvspan(409, 512, color=BAND_GRAY, alpha=0.55, zorder=0)
    ax.axhline(0.20, color=SLATE, linestyle="--", linewidth=0.85, alpha=0.85, zorder=2)
    ax.axvline(409, color=BLUE, linestyle=":", linewidth=0.95, alpha=0.85, zorder=2)
    ax.axvline(431, color=VERMILION, linestyle=":", linewidth=0.95, alpha=0.85, zorder=2)

    ax.plot(j, a2i_raw, color=BLUE, linewidth=0.45, alpha=0.20, zorder=2)
    ax.plot(j, i2a_raw, color=VERMILION, linewidth=0.45, alpha=0.20, zorder=2)
    ax.plot(j, a2i_roll, color=BLUE, linestyle="-", linewidth=1.35, zorder=4)
    ax.plot(j, i2a_roll, color=VERMILION, linestyle="-", linewidth=1.35, zorder=4)

    ax.text(12, 0.23, r"$r = 0.20$ cutoff", fontsize=6.0, color=SLATE, ha="left", va="bottom", zorder=6)
    ax.text(398, 0.84, r"$k_{\mathrm{A2I}}=409$", fontsize=5.9, color=BLUE, ha="right", va="top", zorder=6)
    ax.text(398, 0.72, r"$k_{\mathrm{I2A}}=431$", fontsize=5.9, color=VERMILION, ha="right", va="top", zorder=6)

    ax.set_xticks([1, 128, 256, 384, 512])
    ax.set_xlim(1, 512)
    ax.set_ylim(-0.04, 0.98)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel(r"Target PC index $j$", labelpad=3)
    ax.set_ylabel(r"Anchor alignment $r_j$ (5-fold CV)", fontsize=7.6, labelpad=2)
    ax.set_title("(b) Per-PC Alignment", pad=7)

    # ------------------------------------------------------------------
    # Panel (c): PCA Subspace Sweep under Cosine Similarity (+/-1 std)
    # ------------------------------------------------------------------
    ax = axes[2]
    style_axis(ax)

    ax.axvline(409, color=BLUE, linestyle=":", linewidth=0.9, alpha=0.8, zorder=2)
    ax.axvline(431, color=VERMILION, linestyle=":", linewidth=0.9, alpha=0.8, zorder=2)

    series_specs = [
        ("AVE-4097", "A2I", BLUE, "o", BLUE),
        ("AVE-4097", "I2A", VERMILION, "o", VERMILION),
        ("Flickr-5000", "A2I", BLUE, "^", "white"),
        ("Flickr-5000", "I2A", VERMILION, "^", "white"),
    ]
    for ds, direction, color, marker, mfc in series_specs:
        sub = pca_df[(pca_df["dataset"] == ds) & (pca_df["direction"] == direction)].sort_values("k")
        ks = sub["k"].to_numpy(dtype=float)
        ms = 3.0 if marker == "o" else 3.3
        mew = 0.8 if mfc != "white" else 0.9

        cos_m = sub["map"].to_numpy(dtype=float)
        cos_s = sub["map_std"].to_numpy(dtype=float)
        ax.fill_between(ks, cos_m - cos_s, cos_m + cos_s, color=color, alpha=0.10, linewidth=0, zorder=1)
        ax.plot(
            ks, cos_m, color=color, linestyle="-", marker=marker, markersize=ms,
            markerfacecolor=mfc, markeredgewidth=mew, linewidth=1.25, zorder=4,
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256, 512])
    ax.set_xticklabels(["16", "32", "64", "128", "256", "512"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlim(13.5, 620)
    ax.set_ylim(1.25, 4.05)
    ax.set_yticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_xlabel(r"PCA subspace dimension $k$", labelpad=3)
    ax.set_ylabel(r"Cosine mAP (%, $\uparrow$)", labelpad=2)
    ax.set_title("(c) PCA Truncation (Cosine)", pad=7)

    # ------------------------------------------------------------------
    # Shared compact top legend (2 clean rows)
    # ------------------------------------------------------------------
    legend_row1 = [
        Line2D([0], [0], color=BLUE, lw=1.35, ls="-", marker="o", ms=3.4, label="A2I (AVE / CLIP PCs)"),
        Line2D([0], [0], color=VERMILION, lw=1.35, ls="-", marker="o", ms=3.4, label="I2A (AVE / CLAP PCs)"),
        Line2D([0], [0], color=BLUE, lw=1.3, ls="-", marker="^", mfc="white", mew=0.95, ms=3.7, label="A2I (Flickr)"),
        Line2D([0], [0], color=VERMILION, lw=1.3, ls="-", marker="^", mfc="white", mew=0.95, ms=3.7, label="I2A (Flickr)"),
    ]
    legend_row2 = [
        Line2D([0], [0], color=SLATE, lw=0.9, ls="--", label="Dashed: Oracle / r=0.20"),
        Line2D([0], [0], color=SLATE, lw=0.9, ls="-.", label="Dash-dot: Cross-domain (AVE)"),
        Line2D([0], [0], color=GRAY, lw=1.05, ls=":", label="Dotted: Uncentered / k cutoff"),
    ]
    leg1 = fig.legend(
        handles=legend_row1,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=4,
        frameon=False,
        columnspacing=0.95,
        handlelength=1.6,
        handletextpad=0.4,
        fontsize=6.8,
    )
    fig.add_artist(leg1)
    fig.legend(
        handles=legend_row2,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.905),
        ncol=3,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.7,
        handletextpad=0.4,
        fontsize=6.6,
    )

    # Check text and title/ylabel bounding boxes for overlap within each axis
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for idx, ax_i in enumerate(axes):
        boxes = []
        for txt in ax_i.texts:
            bb = txt.get_window_extent(renderer=renderer)
            for prev_txt, prev_bb in boxes:
                if bb.overlaps(prev_bb):
                    print(f"[WARN] Text overlap in panel {idx}: '{txt.get_text()}' vs '{prev_txt.get_text()}'")
            boxes.append((txt, bb))
        title_bb = ax_i.title.get_window_extent(renderer=renderer)
        ylabel_bb = ax_i.yaxis.label.get_window_extent(renderer=renderer)
        if title_bb.overlaps(ylabel_bb):
            print(f"[WARN] Title vs Y-label overlap in panel {idx}!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "fig_icisn_analysis.pdf"
    png_path = OUT_DIR / "fig_icisn_analysis.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def center_crop_aspect(img: Image.Image, target_ratio: float = 16.0 / 10.0) -> Image.Image:
    """Center-crop an RGB PIL image to an exact aspect ratio (width/height) with zero letterboxing."""
    img = img.convert("RGB")
    w, h = img.size
    curr_ratio = w / h
    if abs(curr_ratio - target_ratio) < 1e-4:
        return img
    if curr_ratio > target_ratio:
        new_w = int(round(h * target_ratio))
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))
    new_h = int(round(w / target_ratio))
    top = (h - new_h) // 2
    return img.crop((0, top, w, top + new_h))


def draw_speaker_icon(ax: plt.Axes, x0: float, y0: float, size: float = 0.018) -> None:
    """Draw a crisp minimal vector speaker icon in figure/axes fraction coordinates."""
    # Speaker body (rectangle) + cone (trapezoid)
    body_w = size * 0.34
    body_h = size * 0.42
    cone_w = size * 0.36
    cone_h = size * 0.88

    # Coordinates in axes fraction
    by = y0 - body_h / 2
    rect = Rectangle((x0, by), body_w, body_h, facecolor="#111827", edgecolor="none", transform=ax.transAxes, clip_on=False)
    ax.add_patch(rect)

    cone = Polygon(
        [
            (x0 + body_w * 0.9, y0 - body_h / 2),
            (x0 + body_w + cone_w, y0 - cone_h / 2),
            (x0 + body_w + cone_w, y0 + cone_h / 2),
            (x0 + body_w * 0.9, y0 + body_h / 2),
        ],
        closed=True,
        facecolor="#111827",
        edgecolor="none",
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(cone)

    # Two subtle soundwave arcs
    cx = x0 + body_w + cone_w + size * 0.04
    for r_scale in (0.42, 0.78):
        arc = Arc(
            (cx, y0),
            width=size * r_scale,
            height=size * r_scale * 1.45,
            angle=0,
            theta1=-48,
            theta2=48,
            linewidth=0.95,
            color="#111827",
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.add_patch(arc)


def build_figure_2_qualitative() -> None:
    """Build simplified 3x3 qualitative A2I top-3 retrieval grid."""
    with open(QUAL_DIR / "manifest_icisn_top3.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    ave_map = {c["query_id"]: c for c in manifest["ave_candidates"]}
    flk_map = {c["query_id"]: c for c in manifest["flickr_candidates"]}

    # Selected 3 visually cleanest, most unmistakable rows (2 AVE + 1 Flickr-SoundNet)
    selected_rows = [
        ("ave", "0NV_lqGSV2s", "Cat meowing", "AVE", ave_map["0NV_lqGSV2s"]),
        ("ave", "2vqn1vRl-No", "Chainsaw", "AVE", ave_map["2vqn1vRl-No"]),
        ("flickr", "12245290084", "Rushing waterfall", "Flickr-SoundNet", flk_map["12245290084"]),
    ]

    fig = plt.figure(figsize=(6.4, 3.65), dpi=300, facecolor="white")

    # Layout geometry in figure coordinates
    n_rows, n_cols = 3, 3
    left_m = 0.02
    right_m = 0.98
    top_m = 0.925
    bottom_m = 0.02
    col_gap = 0.024
    row_header_h = 0.055
    row_gap = 0.032

    total_w = right_m - left_m - col_gap * (n_cols - 1)
    cell_w = total_w / n_cols

    total_h = top_m - bottom_m - n_rows * row_header_h - (n_rows - 1) * row_gap
    cell_h = total_h / n_rows

    # Full-figure overlay axes for crisp headers and speaker icons
    overlay = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    overlay.set_xticks([])
    overlay.set_yticks([])
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)

    # Subtle top column labels
    col_titles = ["Rank 1 (Ground Truth)", "Rank 2", "Rank 3"]
    for c_idx, c_title in enumerate(col_titles):
        cx = left_m + c_idx * (cell_w + col_gap) + cell_w / 2.0
        overlay.text(
            cx,
            0.968,
            c_title,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold" if c_idx == 0 else "normal",
            color=GT_GREEN if c_idx == 0 else "#4B5563",
        )

    # Compute exact pixel aspect ratio of each cell in inches to avoid any whitespace padding
    fig_w_in, fig_h_in = fig.get_size_inches()
    cell_aspect = (cell_w * fig_w_in) / (cell_h * fig_h_in)

    for r_idx, (sub, qid, title_main, ds_tag, entry) in enumerate(selected_rows):
        row_top = top_m - r_idx * (row_header_h + cell_h + row_gap)
        img_top = row_top - row_header_h
        img_bottom = img_top - cell_h

        # Speaker icon + bold query label above the row (left-aligned)
        header_y = img_top + row_header_h * 0.44
        draw_speaker_icon(overlay, x0=left_m + 0.002, y0=header_y, size=0.022)
        overlay.text(
            left_m + 0.036,
            header_y,
            f"{title_main} ",
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=TEXT_BLACK,
        )
        # Approximate dataset tag x-offset using clean separated label
        # Better: render in a single mathtext/plain string or measure exact width
        # Let's place dataset tag right after bold query label via renderer width
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        t_main = overlay.texts[-1]
        bb = t_main.get_window_extent(renderer=renderer)
        x_after = bb.x1 / (fig_w_in * fig.dpi)
        overlay.text(
            x_after + 0.004,
            header_y,
            f"({ds_tag})",
            ha="left",
            va="center",
            fontsize=7.8,
            fontweight="normal",
            color="#4B5563",
        )

        for c_idx, img_id in enumerate(entry["top3_ids"]):
            x0 = left_m + c_idx * (cell_w + col_gap)
            ax_img = fig.add_axes([x0, img_bottom, cell_w, cell_h])
            img_path = QUAL_DIR / sub / f"{img_id}.jpg"
            im = center_crop_aspect(Image.open(img_path), target_ratio=cell_aspect)
            ax_img.imshow(im, aspect="auto")
            ax_img.set_xticks([])
            ax_img.set_yticks([])

            is_gt = (img_id == qid) and (c_idx == 0)
            border_color = GT_GREEN if is_gt else LIGHT_GRAY
            border_lw = 1.75 if is_gt else 0.75
            for spine in ax_img.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(border_lw)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "fig_icisn_qualitative.pdf"
    png_path = OUT_DIR / "fig_icisn_qualitative.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ICISN 2027 publication figures.")
    parser.add_argument(
        "--only",
        choices=["all", "analysis", "qualitative"],
        default="all",
        help="Which figure(s) to build (default: all).",
    )
    args = parser.parse_args()
    configure_matplotlib()
    if args.only in ("all", "analysis"):
        build_figure_1_analysis()
    if args.only in ("all", "qualitative"):
        build_figure_2_qualitative()


if __name__ == "__main__":
    main()
