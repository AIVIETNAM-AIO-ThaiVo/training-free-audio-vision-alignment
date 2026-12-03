from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Anthropic-Inspired Editorial Infographic Style
# Core: Pure white canvas + dark charcoal typography + soft pastel fills
#       + selective vivid accents + borderless flat vector shapes
# ---------------------------------------------------------------------------
COLORS = {
    "bg": "#FFFFFF",
    "panel_tint": "#F7F5F0",      # Soft warm linen pill (borderless)
    "charcoal": "#292929",        # Primary text & headings
    "subtext": "#5C5C5C",         # Secondary text
    "axis": "#8C8C8C",            # Ticks & secondary labels
    "spine": "#D6D3CE",           # Thin clean axes
    "grid": "#ECEAE4",            # Subtle warm gray grid
    # Harmonious editorial accents
    "burnt_orange": "#D97757",    # Vivid highlight / milestone / A2I primary
    "peach": "#F2C6A0",           # Warm pastel peach
    "sage": "#6E9C82",            # Soft sage green / CLIP / I2A primary
    "sage_light": "#B8D4C3",      # Pastel sage
    "slate_blue": "#5B7FA6",      # Muted editorial blue / CLAP / Inductive
    "blue_light": "#B5CBE0",      # Pastel blue
    "plum": "#8E7AB5",            # Muted lavender-plum
    "ochre": "#D4A359",           # Warm ochre
    "stone": "#B8B3AA",           # Neutral warm stone (baseline)
    "stone_light": "#DDD9D2",     # Light stone
    "rose": "#C96A73",            # Muted editorial rose
}


def apply_editorial_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "font.weight": "regular",
        "text.color": COLORS["charcoal"],
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": COLORS["charcoal"],
        "axes.labelsize": 9.5,
        "axes.labelcolor": COLORS["charcoal"],
        "axes.edgecolor": COLORS["spine"],
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": COLORS["bg"],
        "figure.facecolor": COLORS["bg"],
        "savefig.facecolor": COLORS["bg"],
        "xtick.color": COLORS["subtext"],
        "ytick.color": COLORS["subtext"],
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.75,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
    })


def add_banner(fig: plt.Figure, text: str, y: float = 0.03) -> None:
    fig.text(
        0.5,
        y,
        text,
        ha="center",
        va="center",
        fontsize=8.9,
        color=COLORS["subtext"],
        bbox=dict(
            boxstyle="round,pad=0.52,rounding_size=0.35",
            facecolor=COLORS["panel_tint"],
            edgecolor="none",
        ),
    )


def check_text_overlaps(fig: plt.Figure, fig_name: str) -> int:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overlaps = 0
    for ax_idx, ax in enumerate(fig.axes):
        boxes = []
        for txt in ax.texts:
            if not txt.get_visible() or not txt.get_text().strip():
                continue
            patch = txt.get_bbox_patch()
            bb = patch.get_window_extent(renderer) if patch is not None else txt.get_window_extent(renderer)
            boxes.append((txt.get_text().strip().replace("\n", " ")[:28], bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps += 1
                    print(f"[WARN][{fig_name}] ax{ax_idx} overlap: '{boxes[i][0]}' vs '{boxes[j][0]}'")
    print(f"[QA][{fig_name}] Text overlap count: {overlaps}")
    return overlaps


def style_legend(ax: plt.Axes, **kwargs) -> None:
    leg = ax.legend(**kwargs)
    if leg is not None:
        frame = leg.get_frame()
        frame.set_facecolor(COLORS["panel_tint"])
        frame.set_edgecolor("none")
        frame.set_alpha(0.92)


# ---------------------------------------------------------------------------
# Figure 1: Within-Encoder Modality Gap UMAP
# ---------------------------------------------------------------------------
def plot_fig1_umap_modality_gap(umap_npz: dict, gap_metrics: dict, out_dir: Path) -> Path:
    n_pair = len(umap_npz["pair_sample_idx"])
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.6), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.86, bottom=0.105, wspace=0.22, hspace=0.34)

    clap_gap = gap_metrics["within_encoder_gaps"]["clap_audio_vs_text"]
    clip_gap = gap_metrics["within_encoder_gaps"]["clip_image_vs_text"]

    panels = [
        (
            axes[0, 0],
            umap_npz["umap_clap_gap_raw"],
            "A. Within-CLAP Space (Raw L2-Normalized)",
            f"Centroid L2 = {clap_gap['centroid_l2_distance']:.3f}  |  Cosine = {clap_gap['centroid_cosine']:.3f}  |  Gap/Radius = {clap_gap['gap_to_radius_ratio']:.2f}",
            "CLAP Audio (Flickr)",
            "CLAP Text (Anchors)",
            COLORS["slate_blue"],
            COLORS["burnt_orange"],
        ),
        (
            axes[0, 1],
            umap_npz["umap_clap_gap_centered"],
            "B. Within-CLAP Space (Per-Modality Centered)",
            "Subtracting separate audio and text means collapses the 1st-moment cone offset",
            "CLAP Audio (Centered)",
            "CLAP Text (Centered)",
            COLORS["slate_blue"],
            COLORS["burnt_orange"],
        ),
        (
            axes[1, 0],
            umap_npz["umap_clip_gap_raw"],
            "C. Within-CLIP Space (Raw L2-Normalized)",
            f"Centroid L2 = {clip_gap['centroid_l2_distance']:.3f}  |  Cosine = {clip_gap['centroid_cosine']:.3f}  |  Gap/Radius = {clip_gap['gap_to_radius_ratio']:.2f}",
            "CLIP Image (Flickr)",
            "CLIP Text (Anchors)",
            COLORS["sage"],
            COLORS["plum"],
        ),
        (
            axes[1, 1],
            umap_npz["umap_clip_gap_centered"],
            "D. Within-CLIP Space (Per-Modality Centered)",
            "Subtracting separate image and text means merges the visual and textual cones",
            "CLIP Image (Centered)",
            "CLIP Text (Centered)",
            COLORS["sage"],
            COLORS["plum"],
        ),
    ]

    for ax, coords, title, subtitle, lbl_a, lbl_b, col_a, col_b in panels:
        pts_a = coords[:n_pair]
        pts_b = coords[n_pair:]
        ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
        ax.scatter(pts_a[:, 0], pts_a[:, 1], s=9, alpha=0.50, color=col_a, linewidths=0, label=lbl_a, zorder=3)
        ax.scatter(pts_b[:, 0], pts_b[:, 1], s=9, alpha=0.50, color=col_b, linewidths=0, label=lbl_b, zorder=3)
        ax.set_title(title, loc="left", pad=18, fontsize=11.0, fontweight="bold")
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=COLORS["subtext"], va="bottom", ha="left")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        style_legend(ax, frameon=True, markerscale=2.2, loc="upper right")

    fig.suptitle(
        "Modality Gap Diagnosis Inside CLAP and CLIP Embedding Spaces",
        fontsize=14.5, fontweight="bold", y=0.955, color=COLORS["charcoal"],
    )
    fig.text(
        0.5, 0.915,
        "2D UMAP projections of 1,500 paired Flickr-SoundNet items and text anchors before and after per-modality centering",
        ha="center", va="center", fontsize=9.8, color=COLORS["subtext"],
    )
    add_banner(
        fig,
        "Key Finding: Both CLAP (Gap/Radius = 0.80) and CLIP (Gap/Radius = 1.46) place audio/image embeddings in cones separated from text anchors; per-modality centering closes the gap.",
        y=0.03,
    )

    out_path = out_dir / "fig1_umap_modality_gap.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: Flickr Structure, Spectral Anisotropy & Cross-Modal UMAP
# ---------------------------------------------------------------------------
def plot_fig2_flickr_and_crossmodal(umap_npz: dict, gap_metrics: dict, flickr_meta: pd.DataFrame, out_dir: Path) -> Path:
    n_pair = len(umap_npz["pair_sample_idx"])
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.86, bottom=0.105, wspace=0.25, hspace=0.36)

    shard_palette = [
        "#5B7FA6", "#D97757", "#6E9C82", "#8E7AB5", "#D4A359",
        "#C96A73", "#6B9EA8", "#A98B68", "#7D8A97", "#B5838D",
    ]
    codes = flickr_meta["folder_group"].astype(int).to_numpy() % len(shard_palette)
    point_colors = [shard_palette[c] for c in codes]

    # A: Flickr Audio Full
    ax = axes[0, 0]
    coords = umap_npz["umap_flickr_audio_full"]
    ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
    ax.scatter(coords[:, 0], coords[:, 1], c=point_colors, s=5, alpha=0.55, linewidths=0, zorder=3)
    ax.set_title("A. Flickr-SoundNet Audio Space", loc="left", pad=16)
    ax.text(0.0, 1.02, "5,000 CLAP audio clips colored by folder shard", transform=ax.transAxes, fontsize=8.3, color=COLORS["subtext"])
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    # B: Flickr Image Full
    ax = axes[0, 1]
    coords = umap_npz["umap_flickr_image_full"]
    ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
    ax.scatter(coords[:, 0], coords[:, 1], c=point_colors, s=5, alpha=0.55, linewidths=0, zorder=3)
    ax.set_title("B. Flickr-SoundNet Image Space", loc="left", pad=16)
    ax.text(0.0, 1.02, "5,000 CLIP images colored by folder shard", transform=ax.transAxes, fontsize=8.3, color=COLORS["subtext"])
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    # C: Eigenvalue Spectrum (Anisotropy)
    ax = axes[0, 2]
    ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
    spec_items = [
        ("eig_clap_text", "CLAP Text (PR=12.1)", COLORS["burnt_orange"], "-"),
        ("eig_clap_audio", "CLAP Audio (PR=24.3)", COLORS["slate_blue"], "-"),
        ("eig_clip_text", "CLIP Text (PR=38.7)", COLORS["plum"], "--"),
        ("eig_clip_image", "CLIP Image (PR=61.4)", COLORS["sage"], "--"),
    ]
    for key, lbl, col, ls in spec_items:
        eig = np.asarray(umap_npz[key], dtype=np.float64)
        eig = eig / np.sum(eig)
        xs = np.arange(1, len(eig) + 1)
        ax.plot(xs, eig, color=col, linestyle=ls, linewidth=2.0, label=lbl, zorder=4)
    ax.axvline(128, color=COLORS["burnt_orange"], linestyle=":", linewidth=1.2, zorder=2)
    ax.text(135, 0.08, "k = 128\n(99.1% CLAP var)", fontsize=8.0, color=COLORS["burnt_orange"], fontweight="bold", zorder=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 512)
    ax.set_xlabel("Principal Component Rank (log)")
    ax.set_ylabel("Explained Variance Ratio (log)")
    ax.set_title("C. Spectral Anisotropy (Eigenspectra)", loc="left", pad=16)
    ax.text(0.0, 1.02, "CLAP collapses rapidly; low-variance tail amplifies noise", transform=ax.transAxes, fontsize=8.3, color=COLORS["subtext"])
    style_legend(ax, frameon=True, loc="lower left", fontsize=7.9)

    # Row 2: Cross-Modal Mapped Audio vs CLIP Image
    cm_gaps = gap_metrics["cross_modal_mapped_gaps"]
    cross_panels = [
        (
            axes[1, 0],
            umap_npz["umap_mapped_uncentered"],
            "D. Mapped Audio vs Image: Uncentered",
            f"Centroid L2 = {cm_gaps['uncentered']['centroid_l2_distance']:.3f}  |  Gap/Radius = {cm_gaps['uncentered']['gap_to_radius_ratio']:.2f}",
        ),
        (
            axes[1, 1],
            umap_npz["umap_mapped_centered_anchor"],
            "E. Mapped Audio vs Image: Anchor Mean",
            f"Centroid L2 = {cm_gaps['centered_anchor']['centroid_l2_distance']:.3f}  |  Gap/Radius = {cm_gaps['centered_anchor']['gap_to_radius_ratio']:.2f}",
        ),
        (
            axes[1, 2],
            umap_npz["umap_mapped_whitening_modality"],
            "F. Mapped Audio vs Image: Modality Aligned",
            f"Centroid L2 = {cm_gaps['whitening_modality_a01']['centroid_l2_distance']:.3f}  |  Gap/Radius = {cm_gaps['whitening_modality_a01']['gap_to_radius_ratio']:.2f}",
        ),
    ]
    for ax, coords, title, subtitle in cross_panels:
        p_a = coords[:n_pair]
        p_i = coords[n_pair:]
        ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
        ax.scatter(p_a[:, 0], p_a[:, 1], s=7, alpha=0.48, color=COLORS["slate_blue"], linewidths=0, label="Mapped CLAP Audio", zorder=3)
        ax.scatter(p_i[:, 0], p_i[:, 1], s=7, alpha=0.48, color=COLORS["sage"], linewidths=0, label="True CLIP Image", zorder=3)
        ax.set_title(title, loc="left", pad=16)
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.3, color=COLORS["subtext"])
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        style_legend(ax, frameon=True, markerscale=2.2, loc="upper right", fontsize=7.9)

    fig.suptitle(
        "Flickr-SoundNet Geometry, Spectral Anisotropy, and Cross-Modal Alignment",
        fontsize=14.5, fontweight="bold", y=0.955, color=COLORS["charcoal"],
    )
    fig.text(
        0.5, 0.915,
        "Effective rank (Participation Ratio) highlights why CLAP's narrow cone requires modality-level centering and PCA truncation",
        ha="center", va="center", fontsize=9.8, color=COLORS["subtext"],
    )
    add_banner(
        fig,
        "Observation: Anchor-centered Procrustes leaves a large cross-modal offset (Gap/Radius = 1.48); removing per-modality centroids merges the audio and image manifolds.",
        y=0.03,
    )

    out_path = out_dir / "fig2_flickr_structure_and_crossmodal_umap.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Ablation 1 — Centering & 2nd-Moment (Bidirectional: A2I & I2A)
# Metrics strictly: Recall@1, Recall@5, mAP
# ---------------------------------------------------------------------------
def plot_fig3_moments_bidirectional(df_moments: pd.DataFrame, out_dir: Path) -> Path:
    order_specs = [
        ("Procrustes (Uncentered)", "Uncentered"),
        ("Procrustes (Centered: Anchor Mean)", "Anchor\nMean"),
        ("Procrustes (Centered: Modality Mean, Centered Space)", "Modality\nMean (Zero)"),
        ("2_whitening_anchor", "Whitening\n(Anchor)"),
        ("3_coral_anchor", "CORAL\n(Anchor)"),
        ("4_whitening_modality", "Whitening\n(Modality)"),
        ("5_coral_modality", "CORAL\n(Modality)"),
    ]

    best_rows = []
    for key, short_lbl in order_specs:
        sub = df_moments[df_moments["method"] == key]
        if sub.empty:
            sub = df_moments[df_moments["family"] == key]
        row = sub.sort_values("a2i_map", ascending=False).iloc[0].to_dict()
        alpha_val = row.get("alpha")
        if pd.notna(alpha_val):
            short_lbl = f"{short_lbl}\n(a={alpha_val:g})"
        row["short_label"] = short_lbl
        best_rows.append(row)
    best_df = pd.DataFrame(best_rows)

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.0), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.855, bottom=0.105, wspace=0.22, hspace=0.38)

    directions = [
        (0, "a2i", "Audio -> Image", "A. Audio -> Image: Centering & 2nd-Moment (R@1, R@5, mAP)", "B. Audio -> Image: Covariance Shrinkage Sensitivity (mAP)"),
        (1, "i2a", "Image -> Audio", "C. Image -> Audio: Centering & 2nd-Moment (R@1, R@5, mAP)", "D. Image -> Audio: Covariance Shrinkage Sensitivity (mAP)"),
    ]

    bar_colors = {
        "r1": COLORS["slate_blue"],
        "r5": COLORS["sage"],
        "map": COLORS["burnt_orange"],
    }
    fam_styles = [
        ("2_whitening_anchor", "Whitening (Anchor)", COLORS["ochre"], "--", "s"),
        ("3_coral_anchor", "CORAL (Anchor)", COLORS["burnt_orange"], ":", "^"),
        ("4_whitening_modality", "Whitening (Modality)", COLORS["sage"], "-", "o"),
        ("5_coral_modality", "CORAL (Modality)", COLORS["plum"], "-", "D"),
    ]

    x = np.arange(len(best_df))
    w = 0.26

    for row_idx, prefix, dir_lbl, title_l, title_r in directions:
        # Left: Grouped bars (R@1, R@5, mAP)
        ax1 = axes[row_idx, 0]
        ax1.grid(True, axis="y", linestyle="--", alpha=0.8, zorder=0)

        r1_vals = best_df[f"{prefix}_r1"] * 100
        r5_vals = best_df[f"{prefix}_r5"] * 100
        map_vals = best_df[f"{prefix}_map"] * 100

        # Highlight best column (Modality Mean Zero) with subtle pastel backdrop
        ax1.axvspan(2 - 0.44, 2 + 0.44, color=COLORS["panel_tint"], zorder=0)

        b1 = ax1.bar(x - w, r1_vals, width=w, color=bar_colors["r1"], edgecolor="none", label="Recall@1 (%)", zorder=3)
        b2 = ax1.bar(x, r5_vals, width=w, color=bar_colors["r5"], edgecolor="none", label="Recall@5 (%)", zorder=3)
        b3 = ax1.bar(x + w, map_vals, width=w, color=bar_colors["map"], edgecolor="none", label="mAP (%)", zorder=3)

        ymax = max(r5_vals.max(), map_vals.max()) * 1.28
        ax1.set_ylim(0, max(ymax, 1.0))
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + ymax * 0.018,
                    f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.3, color=COLORS["charcoal"], zorder=6,
                )

        ax1.set_xticks(x)
        ax1.set_xticklabels(best_df["short_label"], fontsize=8.1)
        ax1.set_ylabel("Score (%)")
        ax1.set_title(title_l, loc="left", pad=10)
        style_legend(ax1, frameon=True, loc="upper right", ncol=3)

        # Right: Shrinkage alpha sensitivity on mAP
        ax2 = axes[row_idx, 1]
        ax2.grid(True, linestyle="--", alpha=0.8, zorder=0)
        for fam, lbl, col, ls, mk in fam_styles:
            sub = df_moments[df_moments["family"] == fam].sort_values("alpha")
            ax2.plot(sub["alpha"], sub[f"{prefix}_map"] * 100, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, zorder=4)

        mod_map = df_moments.loc[df_moments["method"] == "Procrustes (Centered: Modality Mean, Centered Space)", f"{prefix}_map"].values[0] * 100
        anc_map = df_moments.loc[df_moments["method"] == "Procrustes (Centered: Anchor Mean)", f"{prefix}_map"].values[0] * 100
        ax2.axhline(mod_map, color=COLORS["slate_blue"], linestyle="--", linewidth=1.3, label=f"Modality Mean ({mod_map:.2f}%)", zorder=2)
        ax2.axhline(anc_map, color=COLORS["stone"], linestyle=":", linewidth=1.4, label=f"Anchor Mean ({anc_map:.2f}%)", zorder=2)

        ax2.set_xscale("log")
        ax2.set_xlabel("Covariance Shrinkage alpha (log scale)")
        ax2.set_ylabel("mAP (%)")
        ax2.set_ylim(0, mod_map * 1.38)
        ax2.set_title(title_r, loc="left", pad=10)
        style_legend(ax2, frameon=True, loc="upper left", fontsize=7.5, ncol=2)

    fig.suptitle(
        "Ablation 1: Centering and Second-Moment Alignment Across Both Retrieval Directions",
        fontsize=14.5, fontweight="bold", y=0.955, color=COLORS["charcoal"],
    )
    fig.text(
        0.5, 0.915,
        "Zero-shot bidirectional retrieval on 5,000 Flickr-SoundNet pairs (Recall@1, Recall@5, mAP)",
        ha="center", va="center", fontsize=9.8, color=COLORS["subtext"],
    )
    add_banner(
        fig,
        "Key Finding: Per-modality 1st-moment centering yields the strongest full-dim gains in both A2I and I2A; full-dim Whitening/CORAL hurts retrieval by amplifying low-variance tail noise.",
        y=0.03,
    )

    out_path = out_dir / "fig3_ablation_moments_bidirectional.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: Ablations 2 & 3 — PCA Subspace (k) and Anchor Count (N)
# Bidirectional (A2I & I2A) for Recall@1, Recall@5, mAP
# ---------------------------------------------------------------------------
def plot_fig4_pca_and_anchor_bidirectional(
    df_pca: pd.DataFrame,
    df_anchor: pd.DataFrame,
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.855, bottom=0.105, wspace=0.23, hspace=0.35)

    # Panel A: PCA-k sweep — mAP (A2I solid vs I2A dashed)
    ax = axes[0, 0]
    ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
    ax.axvspan(112, 208, color=COLORS["peach"], alpha=0.22, zorder=0, label="Optimum zone (k=128-192)")
    pca_specs = [
        ("pca_modality_mean_kspace", "Modality Mean", COLORS["burnt_orange"], "o"),
        ("pca_anchor_mean", "Anchor Mean", COLORS["stone"], "s"),
        ("pca_whitening_modality", "PCA + Whitening", COLORS["sage"], "D"),
    ]
    for var, lbl, col, mk in pca_specs:
        sub = df_pca[df_pca["variant"] == var].sort_values("k")
        ax.plot(sub["k"], sub["a2i_map"] * 100, color=col, linestyle="-", marker=mk, linewidth=2.1, markersize=5.0, label=f"{lbl} (A2I)", zorder=4)
        ax.plot(sub["k"], sub["i2a_map"] * 100, color=col, linestyle="--", marker=mk, linewidth=1.6, markersize=4.2, alpha=0.82, label=f"{lbl} (I2A)", zorder=3)
    ax.axvline(128, color=COLORS["burnt_orange"], linestyle=":", linewidth=1.2, zorder=2)
    ax.set_xlabel("PCA Subspace Dimension k")
    ax.set_ylabel("mAP (%)")
    ax.set_title("A. PCA Subspace Sweep: mAP (A2I vs I2A)", loc="left", pad=10)
    style_legend(ax, frameon=True, loc="lower right", fontsize=7.4, ncol=2)

    # Panel B: PCA-k sweep — Recall@1 & Recall@5 for Modality Mean (A2I vs I2A)
    ax = axes[0, 1]
    ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
    ax.axvspan(112, 208, color=COLORS["peach"], alpha=0.22, zorder=0)
    sub_mod = df_pca[df_pca["variant"] == "pca_modality_mean_kspace"].sort_values("k")
    ax.plot(sub_mod["k"], sub_mod["a2i_r5"] * 100, color=COLORS["burnt_orange"], linestyle="-", marker="o", linewidth=2.2, markersize=5.5, label="Recall@5 — Audio -> Image", zorder=4)
    ax.plot(sub_mod["k"], sub_mod["i2a_r5"] * 100, color=COLORS["sage"], linestyle="-", marker="s", linewidth=2.2, markersize=5.5, label="Recall@5 — Image -> Audio", zorder=4)
    ax.plot(sub_mod["k"], sub_mod["a2i_r1"] * 100, color=COLORS["slate_blue"], linestyle="--", marker="^", linewidth=1.9, markersize=5.0, label="Recall@1 — Audio -> Image", zorder=4)
    ax.plot(sub_mod["k"], sub_mod["i2a_r1"] * 100, color=COLORS["plum"], linestyle="--", marker="D", linewidth=1.9, markersize=4.8, label="Recall@1 — Image -> Audio", zorder=4)
    ax.axvline(128, color=COLORS["burnt_orange"], linestyle=":", linewidth=1.2, zorder=2)
    ax.set_xlabel("PCA Subspace Dimension k")
    ax.set_ylabel("Recall (%)")
    ax.set_title("B. PCA-k Modality Mean: Recall@1 & Recall@5", loc="left", pad=10)
    style_legend(ax, frameon=True, loc="center right", fontsize=8.0)

    # Panel C: Anchor Count N sweep — mAP (A2I vs I2A)
    ax = axes[1, 0]
    ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
    anc_specs = [
        ("pca128_modality", "PCA-128 Modality", COLORS["burnt_orange"], "o"),
        ("centered_modality", "512-d Modality", COLORS["slate_blue"], "s"),
        ("centered_anchor", "512-d Anchor Mean", COLORS["stone"], "^"),
    ]
    for var, lbl, col, mk in anc_specs:
        sub = df_anchor[(df_anchor["variant"] == var) & (df_anchor["sampling"] == "fit_order")].sort_values("n_anchors")
        ax.plot(sub["n_anchors"], sub["a2i_map"] * 100, color=col, linestyle="-", marker=mk, linewidth=2.1, markersize=5.0, label=f"{lbl} (A2I)", zorder=4)
        ax.plot(sub["n_anchors"], sub["i2a_map"] * 100, color=col, linestyle="--", marker=mk, linewidth=1.6, markersize=4.2, alpha=0.82, label=f"{lbl} (I2A)", zorder=3)
    ax.axvline(2000, color=COLORS["axis"], linestyle=":", linewidth=1.2, zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Basic Text Anchors N (log scale)")
    ax.set_ylabel("mAP (%)")
    ax.set_title("C. Anchor Sample Efficiency: mAP vs N", loc="left", pad=10)
    style_legend(ax, frameon=True, loc="lower right", fontsize=7.4, ncol=2)

    # Panel D: Anchor Count N sweep — Recall@1 & Recall@5 for PCA-128 Modality
    ax = axes[1, 1]
    ax.grid(True, linestyle="--", alpha=0.8, zorder=0)
    sub_p128 = df_anchor[(df_anchor["variant"] == "pca128_modality") & (df_anchor["sampling"] == "fit_order")].sort_values("n_anchors")
    ax.plot(sub_p128["n_anchors"], sub_p128["a2i_r5"] * 100, color=COLORS["burnt_orange"], linestyle="-", marker="o", linewidth=2.2, markersize=5.5, label="Recall@5 — Audio -> Image", zorder=4)
    ax.plot(sub_p128["n_anchors"], sub_p128["i2a_r5"] * 100, color=COLORS["sage"], linestyle="-", marker="s", linewidth=2.2, markersize=5.5, label="Recall@5 — Image -> Audio", zorder=4)
    ax.plot(sub_p128["n_anchors"], sub_p128["a2i_r1"] * 100, color=COLORS["slate_blue"], linestyle="--", marker="^", linewidth=1.9, markersize=5.0, label="Recall@1 — Audio -> Image", zorder=4)
    ax.plot(sub_p128["n_anchors"], sub_p128["i2a_r1"] * 100, color=COLORS["plum"], linestyle="--", marker="D", linewidth=1.9, markersize=4.8, label="Recall@1 — Image -> Audio", zorder=4)
    ax.axvline(2000, color=COLORS["axis"], linestyle=":", linewidth=1.2, zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Basic Text Anchors N (log scale)")
    ax.set_ylabel("Recall (%)")
    ax.set_title("D. Anchor Efficiency (PCA-128): Recall@1 & Recall@5", loc="left", pad=10)
    style_legend(ax, frameon=True, loc="center right", fontsize=8.0)

    fig.suptitle(
        "Ablations 2 & 3: PCA Subspace Dimension (k) and Anchor Scaling (N)",
        fontsize=14.5, fontweight="bold", y=0.955, color=COLORS["charcoal"],
    )
    fig.text(
        0.5, 0.915,
        "Bidirectional retrieval performance on 5,000 Flickr-SoundNet pairs (Recall@1, Recall@5, mAP)",
        ha="center", va="center", fontsize=9.8, color=COLORS["subtext"],
    )
    add_banner(
        fig,
        "Key Finding: Truncating to k = 128-192 peaks both A2I and I2A retrieval by discarding CLAP's noisy tail; anchor scaling saturates cleanly near N = 2,000-4,000 text anchors.",
        y=0.03,
    )

    out_path = out_dir / "fig4_ablation_pca_and_n_bidirectional.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 5: Inductive Calibration Split Test (Bidirectional: A2I & I2A)
# Metrics strictly: Recall@1, Recall@5, mAP
# ---------------------------------------------------------------------------
def plot_fig5_calibration_split_bidirectional(
    df_sum: pd.DataFrame,
    df_sweep: pd.DataFrame,
    df_diag: pd.DataFrame,
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.855, bottom=0.105, wspace=0.22, hspace=0.38)

    def get_row(arch: str, regime: str) -> pd.Series:
        return df_sum[(df_sum["arch"] == arch) & (df_sum["regime"] == regime)].iloc[0]

    groups = [
        ("Uncentered\n(Base)", "512d_uncentered", "baseline_uncentered_4000"),
        ("Anchor Mean\n(Base)", "512d_anchor_mean", "baseline_anchor_mean_4000"),
        ("512-d\nInductive", "512d_centered_zero", "inductive_cal1000_test4000"),
        ("512-d\nOracle", "512d_centered_zero", "transductive_oracle_test4000"),
        ("PCA-128\nInductive", "pca128_kspace", "inductive_cal1000_test4000"),
        ("PCA-128\nOracle", "pca128_kspace", "transductive_oracle_test4000"),
    ]
    x = np.arange(len(groups))
    w = 0.25

    for col_idx, (prefix, title) in enumerate([
        ("a2i", "A. Audio -> Image (4,000 Test Pairs, 5 Seeds)"),
        ("i2a", "B. Image -> Audio (4,000 Test Pairs, 5 Seeds)"),
    ]):
        ax = axes[0, col_idx]
        ax.grid(True, axis="y", linestyle="--", alpha=0.8, zorder=0)
        # Subtle pastel background regions: Baseline vs Inductive/Oracle
        ax.axvspan(-0.5, 1.5, color=COLORS["panel_tint"], zorder=0)
        ax.axvspan(3.5, 5.5, color=COLORS["sage_light"], alpha=0.22, zorder=0)

        r1_m = [get_row(a, r)[f"{prefix}_r1_mean"] * 100 for _, a, r in groups]
        r1_s = [get_row(a, r)[f"{prefix}_r1_std"] * 100 for _, a, r in groups]
        r5_m = [get_row(a, r)[f"{prefix}_r5_mean"] * 100 for _, a, r in groups]
        r5_s = [get_row(a, r)[f"{prefix}_r5_std"] * 100 for _, a, r in groups]
        mp_m = [get_row(a, r)[f"{prefix}_map_mean"] * 100 for _, a, r in groups]
        mp_s = [get_row(a, r)[f"{prefix}_map_std"] * 100 for _, a, r in groups]

        err_kw = {"elinewidth": 0.9, "ecolor": COLORS["subtext"], "capsize": 2.2}
        b1 = ax.bar(x - w, r1_m, width=w, yerr=r1_s, error_kw=err_kw, color=COLORS["slate_blue"], edgecolor="none", label="Recall@1 (%)", zorder=3)
        b2 = ax.bar(x, r5_m, width=w, yerr=r5_s, error_kw=err_kw, color=COLORS["sage"], edgecolor="none", label="Recall@5 (%)", zorder=3)
        b3 = ax.bar(x + w, mp_m, width=w, yerr=mp_s, error_kw=err_kw, color=COLORS["burnt_orange"], edgecolor="none", label="mAP (%)", zorder=3)

        ymax = max(max(r5_m), max(mp_m)) * 1.32
        ax.set_ylim(0, ymax)
        for bars, errs in [(b1, r1_s), (b2, r5_s), (b3, mp_s)]:
            for bar, er in zip(bars, errs):
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + er + ymax * 0.015,
                    f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.2, color=COLORS["charcoal"], zorder=6,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=8.2)
        ax.set_ylabel("Score (%)")
        ax.set_title(title, loc="left", pad=10)
        style_legend(ax, frameon=True, loc="upper left", ncol=3)

    # Bottom row: N_cal Sensitivity Sweep (mAP & Recall@5) for both A2I & I2A
    sweep_agg = (
        df_sweep.groupby(["arch", "n_cal"])[["a2i_map", "i2a_map", "a2i_r5", "i2a_r5"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    sweep_agg.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in sweep_agg.columns]
    ncal_ticks = [25, 50, 100, 250, 500, 1000]

    sweep_panels = [
        (axes[1, 0], "map", "mAP (%) on 4,000 Test Pairs", "C. Calibration Size Sensitivity: mAP (A2I & I2A)"),
        (axes[1, 1], "r5", "Recall@5 (%) on 4,000 Test Pairs", "D. Calibration Size Sensitivity: Recall@5 (A2I & I2A)"),
    ]
    series_cfg = [
        ("pca128_kspace", "a2i", "PCA-128 (A2I)", COLORS["burnt_orange"], "-", "o"),
        ("pca128_kspace", "i2a", "PCA-128 (I2A)", COLORS["sage"], "-", "s"),
        ("512d_centered_zero", "a2i", "512-d Centered (A2I)", COLORS["slate_blue"], "--", "^"),
        ("512d_centered_zero", "i2a", "512-d Centered (I2A)", COLORS["plum"], "--", "D"),
    ]

    for ax, metric, ylabel, title in sweep_panels:
        ax.grid(True, which="major", linestyle="--", alpha=0.8, zorder=0)
        ax.axvline(100, color=COLORS["burnt_orange"], linestyle=":", linewidth=1.2, zorder=2)
        y_min_vals, y_max_vals = [], []
        for arch, prefix, lbl, col, ls, mk in series_cfg:
            sub = sweep_agg[sweep_agg["arch"] == arch].sort_values("n_cal")
            xs = sub["n_cal"].to_numpy()
            ys = sub[f"{prefix}_{metric}_mean"].to_numpy() * 100
            sd = sub[f"{prefix}_{metric}_std"].to_numpy() * 100
            ax.fill_between(xs, ys - sd, ys + sd, color=col, alpha=0.10, zorder=1)
            ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.2, label=lbl, zorder=4)
            y_min_vals.append(np.min(ys - sd))
            y_max_vals.append(np.max(ys + sd))

        # Anchor mean baseline & PCA-128 Oracle reference (A2I)
        ora_a2i = get_row("pca128_kspace", "transductive_oracle_test4000")[f"a2i_{metric}_mean"] * 100
        base_a2i = get_row("512d_anchor_mean", "baseline_anchor_mean_4000")[f"a2i_{metric}_mean"] * 100
        ax.axhline(ora_a2i, color=COLORS["burnt_orange"], linestyle="--", linewidth=1.1, alpha=0.65, label=f"PCA-128 A2I Oracle ({ora_a2i:.2f}%)", zorder=2)
        ax.axhline(base_a2i, color=COLORS["stone"], linestyle=":", linewidth=1.3, label=f"Anchor Base A2I ({base_a2i:.2f}%)", zorder=2)

        y_lo = min(min(y_min_vals), base_a2i) - 0.35
        y_hi = max(max(y_max_vals), ora_a2i) + 0.45
        ax.set_ylim(max(0.0, y_lo), y_hi)
        ax.set_xscale("log")
        ax.set_xticks(ncal_ticks)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xticklabels([str(v) for v in ncal_ticks])
        ax.set_xlabel("Unlabeled Calibration Size N_cal (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=10)
        style_legend(ax, frameon=True, loc="lower right", fontsize=7.5, ncol=2)

    mu_a_cos = df_diag["audio_mu_cos"].mean()
    mu_i_cos = df_diag["image_mu_cos"].mean()
    fig.suptitle(
        "Calibration Split Test: Inductive Cone-Offset Removal Matches Transductive Oracle",
        fontsize=14.5, fontweight="bold", y=0.955, color=COLORS["charcoal"],
    )
    fig.text(
        0.5, 0.915,
        f"1,000 unlabeled calibration items vs 4,000 disjoint test pairs (5 seeds)  |  Centroid Cosine: Audio = {mu_a_cos:.4f}, Image = {mu_i_cos:.4f}",
        ha="center", va="center", fontsize=9.8, color=COLORS["subtext"],
    )
    add_banner(
        fig,
        "Key Finding: Inductive calibration (N_cal = 1,000, zero labels) matches the Transductive Oracle in both A2I and I2A across R@1, R@5, and mAP; N_cal = 100 already saturates performance.",
        y=0.03,
    )

    out_path = out_dir / "fig5_calibration_split_bidirectional.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    apply_editorial_style()

    job1_out = Path(".krun/jobs/20261202-045715-57703d/output/krun_outputs/outputs")
    job2_out = Path(".krun/jobs/20261202-055152-13fffb/output/krun_outputs/outputs")
    bidir_out = Path("outputs/bidirectional")
    fig_dir = Path("figures/anthropic_20261202")
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(job1_out / "modality_gap_metrics.json", encoding="utf-8") as f:
        gap_metrics = json.load(f)
    umap_npz = dict(np.load(job1_out / "umap_and_spectra.npz"))
    flickr_meta = pd.read_csv(job1_out / "flickr_pairs_meta.csv")

    df_moments = pd.read_csv(bidir_out / "ablation_moments_bidir.csv")
    df_pca = pd.read_csv(bidir_out / "ablation_pca_k_bidir.csv")
    df_anchor = pd.read_csv(bidir_out / "ablation_anchor_n_bidir.csv")
    df_cal_sum = pd.read_csv(bidir_out / "calibration_split_summary_bidir.csv")
    df_cal_sweep = pd.read_csv(bidir_out / "calibration_ncal_sweep_bidir.csv")
    df_diag = pd.read_csv(job2_out / "calibration_centroid_diagnostics.csv")

    paths = [
        plot_fig1_umap_modality_gap(umap_npz, gap_metrics, fig_dir),
        plot_fig2_flickr_and_crossmodal(umap_npz, gap_metrics, flickr_meta, fig_dir),
        plot_fig3_moments_bidirectional(df_moments, fig_dir),
        plot_fig4_pca_and_anchor_bidirectional(df_pca, df_anchor, fig_dir),
        plot_fig5_calibration_split_bidirectional(df_cal_sum, df_cal_sweep, df_diag, fig_dir),
    ]
    print("Generated Anthropic-style figures:")
    for p in paths:
        print(" -", p)


if __name__ == "__main__":
    main()
