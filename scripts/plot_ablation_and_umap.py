from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
    "savefig.facecolor": "white",
})

PALETTE = {
    "blue": "#2563EB",
    "orange": "#EA580C",
    "emerald": "#059669",
    "purple": "#7C3AED",
    "rose": "#E11D48",
    "slate": "#475569",
    "muted": "#94A3B8",
    "amber": "#D97706",
    "grid": "#E2E8F0",
    "text": "#0F172A",
}


def check_text_overlaps(fig: plt.Figure, fig_name: str) -> int:
    """Programmatic overlap check across figure & axes text elements."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overlaps = 0
    for ax in fig.axes:
        boxes = []
        for txt in ax.texts:
            if not txt.get_visible() or not txt.get_text().strip():
                continue
            bb = txt.get_window_extent(renderer=renderer)
            if txt.get_bbox_patch() is not None:
                bb = txt.get_bbox_patch().get_window_extent(renderer=renderer)
            boxes.append((txt.get_text().strip()[:24], bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps += 1
                    print(f"[WARN][{fig_name}] Overlap: '{boxes[i][0]}' vs '{boxes[j][0]}'")
    print(f"[QA][{fig_name}] Text overlap count: {overlaps}")
    return overlaps


def plot_umap_modality_gap(umap_npz: dict, gap_metrics: dict, out_dir: Path) -> Path:
    n_pair = len(umap_npz["pair_sample_idx"])
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.0))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.10, wspace=0.22, hspace=0.30)

    clap_gap = gap_metrics["within_encoder_gaps"]["clap_audio_vs_text"]
    clip_gap = gap_metrics["within_encoder_gaps"]["clip_image_vs_text"]

    panels = [
        (
            axes[0, 0],
            umap_npz["umap_clap_gap_raw"],
            "A. Within-CLAP Space (Raw L2-Normalized)",
            f"Centroid L2={clap_gap['centroid_l2_distance']:.3f} | Centroid cos={clap_gap['centroid_cosine']:.3f} | Gap/Radius={clap_gap['gap_to_radius_ratio']:.2f}",
            "CLAP Audio (Flickr)",
            "CLAP Text (Anchors)",
            PALETTE["blue"],
            PALETTE["orange"],
        ),
        (
            axes[0, 1],
            umap_npz["umap_clap_gap_centered"],
            "B. Within-CLAP Space (Per-Modality Centered)",
            "After subtracting separate audio/text means -> cones overlap",
            "CLAP Audio (Centered)",
            "CLAP Text (Centered)",
            PALETTE["blue"],
            PALETTE["orange"],
        ),
        (
            axes[1, 0],
            umap_npz["umap_clip_gap_raw"],
            "C. Within-CLIP Space (Raw L2-Normalized)",
            f"Centroid L2={clip_gap['centroid_l2_distance']:.3f} | Centroid cos={clip_gap['centroid_cosine']:.3f} | Gap/Radius={clip_gap['gap_to_radius_ratio']:.2f}",
            "CLIP Image (Flickr)",
            "CLIP Text (Anchors)",
            PALETTE["emerald"],
            PALETTE["purple"],
        ),
        (
            axes[1, 1],
            umap_npz["umap_clip_gap_centered"],
            "D. Within-CLIP Space (Per-Modality Centered)",
            "After subtracting separate image/text means -> modality gap closed",
            "CLIP Image (Centered)",
            "CLIP Text (Centered)",
            PALETTE["emerald"],
            PALETTE["purple"],
        ),
    ]

    for ax, coords, title, subtitle, lbl_a, lbl_b, col_a, col_b in panels:
        pts_a = coords[:n_pair]
        pts_b = coords[n_pair:]
        ax.grid(True, color=PALETTE["grid"], linewidth=0.6, alpha=0.8, zorder=0)
        ax.scatter(pts_a[:, 0], pts_a[:, 1], s=8, alpha=0.45, color=col_a, linewidths=0, label=lbl_a, zorder=3)
        ax.scatter(pts_b[:, 0], pts_b[:, 1], s=8, alpha=0.45, color=col_b, linewidths=0, label=lbl_b, zorder=3)
        ax.set_title(f"{title}\n{subtitle}", fontsize=10, pad=8, loc="left", color=PALETTE["text"])
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], markerscale=2.2, fontsize=8.5, loc="upper right")

    fig.suptitle(
        "UMAP Diagnosis: Modality Gap Inside CLAP (Audio vs Text) and CLIP (Image vs Text)",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
        color=PALETTE["text"],
    )
    fig.text(
        0.5,
        0.025,
        "Key Insight: Both CLAP and CLIP exhibit a severe cone-separation modality gap (raw audio/image sit far from text anchors). "
        "Per-modality centering collapses the 1st-moment gap before cross-modal alignment.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
    )

    out_path = out_dir / "fig1_umap_modality_gap.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_flickr_and_crossmodal_umap(
    umap_npz: dict,
    gap_metrics: dict,
    flickr_meta: pd.DataFrame,
    out_dir: Path,
) -> Path:
    n_pair = len(umap_npz["pair_sample_idx"])
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5))
    fig.subplots_adjust(left=0.055, right=0.975, top=0.87, bottom=0.10, wspace=0.24, hspace=0.33)

    # Color Flickr full UMAP by folder_group (or top xml_label if meaningful)
    if "xml_label" in flickr_meta.columns and flickr_meta["xml_label"].nunique() > 1:
        top_labels = flickr_meta["xml_label"].value_counts().head(9).index.tolist()
        cat_series = flickr_meta["xml_label"].where(flickr_meta["xml_label"].isin(top_labels), "other")
        cat_title = "XML object label (top 9)"
    else:
        cat_series = flickr_meta["folder_group"].astype(str)
        cat_title = "Flickr folder shard"

    cats = sorted(cat_series.unique())
    cat_map = {c: i for i, c in enumerate(cats)}
    codes = cat_series.map(cat_map).to_numpy()
    cmap = plt.get_cmap("tab10", max(len(cats), 1))

    # Panel A: Flickr Audio Full
    ax = axes[0, 0]
    coords = umap_npz["umap_flickr_audio_full"]
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6, alpha=0.8, zorder=0)
    ax.scatter(coords[:, 0], coords[:, 1], c=codes, cmap=cmap, s=5, alpha=0.55, linewidths=0, zorder=3)
    ax.set_title(f"A. Flickr-SoundNet Audio Space (CLAP, N={len(coords)})\nColored by {cat_title}", fontsize=9.8, loc="left")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    # Panel B: Flickr Image Full
    ax = axes[0, 1]
    coords = umap_npz["umap_flickr_image_full"]
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6, alpha=0.8, zorder=0)
    ax.scatter(coords[:, 0], coords[:, 1], c=codes, cmap=cmap, s=5, alpha=0.55, linewidths=0, zorder=3)
    ax.set_title(f"B. Flickr-SoundNet Image Space (CLIP, N={len(coords)})\nColored by {cat_title}", fontsize=9.8, loc="left")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    # Panel C: Eigenvalue Spectrum (Anisotropy / Effective Rank)
    ax = axes[0, 2]
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6, alpha=0.8, zorder=0)
    dims = np.arange(1, len(umap_npz["eig_clap_text"]) + 1)
    cs = gap_metrics["cone_stats"]
    spec_items = [
        ("eig_clap_text", f"CLAP Text (PR={cs['clap_text_anchors']['effective_rank_pr']:.1f})", PALETTE["orange"], "--"),
        ("eig_clap_audio", f"CLAP Audio (PR={cs['clap_audio_flickr']['effective_rank_pr']:.1f})", PALETTE["blue"], "-"),
        ("eig_clip_text", f"CLIP Text (PR={cs['clip_text_anchors']['effective_rank_pr']:.1f})", PALETTE["purple"], "--"),
        ("eig_clip_image", f"CLIP Image (PR={cs['clip_image_flickr']['effective_rank_pr']:.1f})", PALETTE["emerald"], "-"),
    ]
    for key, lbl, col, ls in spec_items:
        ax.plot(dims, umap_npz[key], label=lbl, color=col, linestyle=ls, linewidth=1.8, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("C. Covariance Eigenvalue Spectrum (Anisotropy)\nParticipation Ratio (PR) = effective dimensionality", fontsize=9.8, loc="left")
    ax.set_xlabel("Principal Component Index (log)")
    ax.set_ylabel("Explained Variance Ratio (log)")
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.0, loc="lower left")

    # Row 2: Cross-Modal Mapped Audio vs True CLIP Image
    cm_gaps = gap_metrics["cross_modal_mapped_gaps"]
    cross_panels = [
        (
            axes[1, 0],
            umap_npz["umap_mapped_uncentered"],
            "D. Mapped Audio vs CLIP Image: Uncentered",
            f"Centroid L2={cm_gaps['uncentered']['centroid_l2_distance']:.3f} | Gap/Rad={cm_gaps['uncentered']['gap_to_radius_ratio']:.2f}",
        ),
        (
            axes[1, 1],
            umap_npz["umap_mapped_centered_anchor"],
            "E. Mapped Audio vs CLIP Image: Centered (Anchor)",
            f"Centroid L2={cm_gaps['centered_anchor']['centroid_l2_distance']:.3f} | Gap/Rad={cm_gaps['centered_anchor']['gap_to_radius_ratio']:.2f}",
        ),
        (
            axes[1, 2],
            umap_npz["umap_mapped_whitening_modality"],
            "F. Mapped Audio vs CLIP Image: Whitening+Procrustes",
            f"Centroid L2={cm_gaps['whitening_modality_a01']['centroid_l2_distance']:.3f} | Gap/Rad={cm_gaps['whitening_modality_a01']['gap_to_radius_ratio']:.2f}",
        ),
    ]
    for ax, coords, title, subtitle in cross_panels:
        p_a = coords[:n_pair]
        p_i = coords[n_pair:]
        ax.grid(True, color=PALETTE["grid"], linewidth=0.6, alpha=0.8, zorder=0)
        ax.scatter(p_a[:, 0], p_a[:, 1], s=7, alpha=0.45, color=PALETTE["blue"], linewidths=0, label="Mapped CLAP Audio", zorder=3)
        ax.scatter(p_i[:, 0], p_i[:, 1], s=7, alpha=0.45, color=PALETTE["emerald"], linewidths=0, label="True CLIP Image", zorder=3)
        ax.set_title(f"{title}\n{subtitle}", fontsize=9.8, loc="left")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], markerscale=2.2, fontsize=8.0, loc="upper right")

    fig.suptitle(
        "Flickr-SoundNet Benchmark Structure, Spectral Anisotropy & Cross-Modal Alignment UMAP",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
        color=PALETTE["text"],
    )
    fig.text(
        0.5,
        0.025,
        "Observation: Anchor-centered Procrustes still leaves a cross-modal gap because audio/image means differ from text means; "
        "modality-level 1st & 2nd moment alignment (Whitening/CORAL) merges the two clouds.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
    )

    out_path = out_dir / "fig2_flickr_structure_and_crossmodal_umap.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_moment_ablation(df_moments: pd.DataFrame, out_dir: Path) -> Path:
    # Select best alpha per family for Panel A, and show alpha sensitivity in Panel B
    best_rows = []
    order_specs = [
        ("Procrustes (Uncentered)", "Uncentered", PALETTE["muted"]),
        ("Procrustes (Centered: Anchor Mean)", "Centered\n(Anchor Mean)", PALETTE["slate"]),
        ("Procrustes (Centered: Modality Mean, Centered Space)", "Centered\n(Modality Mean)", PALETTE["blue"]),
        ("2_whitening_anchor", "Whitening\n(Anchor Stats)", PALETTE["amber"]),
        ("3_coral_anchor", "CORAL\n(Anchor Stats)", PALETTE["orange"]),
        ("4_whitening_modality", "Whitening\n(Modality Stats)", PALETTE["emerald"]),
        ("5_coral_modality", "CORAL\n(Modality Stats)", PALETTE["purple"]),
    ]
    for key, short_lbl, col in order_specs:
        sub = df_moments[df_moments["method"] == key]
        if sub.empty:
            sub = df_moments[df_moments["family"] == key]
        if not sub.empty:
            row = sub.sort_values("mrr", ascending=False).iloc[0].to_dict()
            alpha_val = row.get("alpha")
            if pd.notna(alpha_val):
                short_lbl = f"{short_lbl}\n(a={alpha_val:g})"
            row["short_label"] = short_lbl
            row["color"] = col
            best_rows.append(row)
    best_df = pd.DataFrame(best_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.19, wspace=0.25)

    # Panel A: Grouped bar chart of R@1, R@5, R@10, MRR (%)
    x = np.arange(len(best_df))
    w = 0.25
    ax1.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    b1 = ax1.bar(x - w, best_df["recall_at_1"] * 100, width=w, color=PALETTE["blue"], label="R@1 (%)", zorder=3)
    b2 = ax1.bar(x, best_df["recall_at_10"] * 100, width=w, color=PALETTE["emerald"], label="R@10 (%)", zorder=3)
    b3 = ax1.bar(x + w, best_df["mrr"] * 100, width=w, color=PALETTE["orange"], label="MRR (%)", zorder=3)

    ymax = max(best_df["recall_at_10"].max(), best_df["mrr"].max()) * 100 * 1.25
    ax1.set_ylim(0, max(ymax, 1.0))
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + ymax * 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=PALETTE["text"],
                zorder=6,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(best_df["short_label"], fontsize=8.0)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("A. Centering & 2nd-Moment Alignment (Best Shrinkage a)", fontsize=10.5, loc="left", pad=8)
    ax1.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.5, loc="upper left")

    # Panel B: Shrinkage alpha sensitivity for Whitening & CORAL
    ax2.grid(True, color=PALETTE["grid"], linewidth=0.7, zorder=0)
    fam_styles = [
        ("2_whitening_anchor", "Whitening (Anchor Stats)", PALETTE["amber"], "--", "s"),
        ("3_coral_anchor", "CORAL (Anchor Stats)", PALETTE["orange"], ":", "^"),
        ("4_whitening_modality", "Whitening (Modality Stats)", PALETTE["emerald"], "-", "o"),
        ("5_coral_modality", "CORAL (Modality Stats)", PALETTE["purple"], "-", "D"),
    ]
    for fam, lbl, col, ls, mk in fam_styles:
        sub = df_moments[df_moments["family"] == fam].sort_values("alpha")
        if not sub.empty:
            ax2.plot(sub["alpha"], sub["mrr"] * 100, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, zorder=4)

    base_mrr = df_moments.loc[df_moments["method"] == "Procrustes (Centered: Anchor Mean)", "mrr"].values[0] * 100
    ax2.axhline(base_mrr, color=PALETTE["slate"], linestyle="-.", linewidth=1.4, label=f"Centered Anchor Baseline ({base_mrr:.2f}%)", zorder=2)
    ax2.set_xscale("log")
    ax2.set_xlabel("Covariance Shrinkage alpha (log scale)")
    ax2.set_ylabel("MRR (%)")
    ax2.set_title("B. Shrinkage Sensitivity (Whitening vs CORAL)", fontsize=10.5, loc="left", pad=8)
    ax2.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.0, loc="best")

    fig.suptitle(
        "Ablation 1: Centering & 2nd-Moment Alignment (Whitening / CORAL) on Flickr-SoundNet (5,000 Pairs)",
        fontsize=13,
        fontweight="bold",
        y=0.95,
        color=PALETTE["text"],
    )

    out_path = out_dir / "fig3_procrustes_ablation_moments.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_pca_and_anchor_ablation(df_pca: pd.DataFrame, df_anchor: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))
    fig.subplots_adjust(left=0.07, right=0.96, top=0.88, bottom=0.09, wspace=0.25, hspace=0.33)

    # Top-left: PCA k vs MRR
    ax = axes[0, 0]
    ax.grid(True, color=PALETTE["grid"], linewidth=0.7, zorder=0)
    pca_styles = [
        ("pca_anchor_mean", "PCA-k Procrustes (Anchor Mean)", PALETTE["slate"], "--", "s"),
        ("pca_modality_mean_kspace", "PCA-k Procrustes (Modality Mean)", PALETTE["blue"], "-", "o"),
        ("pca_whitening_modality", "PCA-k + Whitening (Modality Stats)", PALETTE["emerald"], "-", "D"),
    ]
    for var, lbl, col, ls, mk in pca_styles:
        sub = df_pca[df_pca["variant"] == var].sort_values("k")
        ax.plot(sub["k"], sub["mrr"] * 100, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, zorder=4)
    ax.set_xlabel("PCA Subspace Dimension k")
    ax.set_ylabel("MRR (%)")
    ax.set_title("A. PCA Dimensionality Sweep: MRR vs k", fontsize=10.5, loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.2, loc="best")

    # Bottom-left: PCA k vs R@10 & Explained Variance
    ax = axes[1, 0]
    ax.grid(True, color=PALETTE["grid"], linewidth=0.7, zorder=0)
    for var, lbl, col, ls, mk in pca_styles:
        sub = df_pca[df_pca["variant"] == var].sort_values("k")
        ax.plot(sub["k"], sub["recall_at_10"] * 100, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, zorder=4)
    ax.set_xlabel("PCA Subspace Dimension k")
    ax.set_ylabel("Recall@10 (%)")
    ax.set_title("B. PCA Dimensionality Sweep: Recall@10 vs k", fontsize=10.5, loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.2, loc="best")

    # Top-right: Anchor Count N vs MRR
    ax = axes[0, 1]
    ax.grid(True, color=PALETTE["grid"], linewidth=0.7, zorder=0)
    anc_styles = [
        ("uncentered", "Uncentered", PALETTE["muted"], ":", "v"),
        ("centered_anchor", "Centered (Anchor Mean)", PALETTE["slate"], "--", "s"),
        ("centered_modality", "Centered (Modality Mean)", PALETTE["blue"], "-", "o"),
        ("whitening_modality", "Whitening (Modality, a=0.1)", PALETTE["emerald"], "-", "D"),
    ]
    for var, lbl, col, ls, mk in anc_styles:
        sub_fo = df_anchor[(df_anchor["variant"] == var) & (df_anchor["sampling"] == "fit_order")].sort_values("n_anchors")
        sub_rnd = df_anchor[(df_anchor["variant"] == var) & (df_anchor["sampling"] == "random")]
        ax.plot(sub_fo["n_anchors"], sub_fo["mrr"] * 100, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, zorder=4)
        if not sub_rnd.empty:
            grp = sub_rnd.groupby("n_anchors")["mrr"].agg(["mean", "std"]).reset_index()
            ax.fill_between(
                grp["n_anchors"],
                (grp["mean"] - grp["std"].fillna(0)) * 100,
                (grp["mean"] + grp["std"].fillna(0)) * 100,
                color=col,
                alpha=0.12,
                zorder=1,
            )
    ax.set_xscale("log")
    ax.set_xlabel("Number of Basic Anchor Sentences N (log scale)")
    ax.set_ylabel("MRR (%)")
    ax.set_title("C. Anchor Sample Efficiency: MRR vs N (fit_order + random std)", fontsize=10.5, loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.2, loc="best")

    # Bottom-right: Anchor Count N vs Median Rank (lower is better)
    ax = axes[1, 1]
    ax.grid(True, color=PALETTE["grid"], linewidth=0.7, zorder=0)
    for var, lbl, col, ls, mk in anc_styles:
        sub_fo = df_anchor[(df_anchor["variant"] == var) & (df_anchor["sampling"] == "fit_order")].sort_values("n_anchors")
        ax.plot(sub_fo["n_anchors"], sub_fo["median_rank"], label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Basic Anchor Sentences N (log scale)")
    ax.set_ylabel("Median Rank (lower is better)")
    ax.set_title("D. Anchor Sample Efficiency: Median Rank vs N", fontsize=10.5, loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.2, loc="best")

    fig.suptitle(
        "Ablations 2 & 3: PCA Subspace Dimension (k) and Anchor Sentence Count (N) on Flickr-SoundNet",
        fontsize=13,
        fontweight="bold",
        y=0.96,
        color=PALETTE["text"],
    )

    out_path = out_dir / "fig4_procrustes_ablation_pca_and_n.png"
    check_text_overlaps(fig, out_path.name)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    df_moments = pd.read_csv(args.results_dir / "ablation_moments.csv")
    df_pca = pd.read_csv(args.results_dir / "ablation_pca_k.csv")
    df_anchor = pd.read_csv(args.results_dir / "ablation_anchor_n.csv")
    flickr_meta = pd.read_csv(args.results_dir / "flickr_pairs_meta.csv")
    with open(args.results_dir / "modality_gap_metrics.json", encoding="utf-8") as f:
        gap_metrics = json.load(f)
    umap_npz = dict(np.load(args.results_dir / "umap_and_spectra.npz"))

    p1 = plot_umap_modality_gap(umap_npz, gap_metrics, args.figures_dir)
    p2 = plot_flickr_and_crossmodal_umap(umap_npz, gap_metrics, flickr_meta, args.figures_dir)
    p3 = plot_moment_ablation(df_moments, args.figures_dir)
    p4 = plot_pca_and_anchor_ablation(df_pca, df_anchor, args.figures_dir)

    print("Generated figures:")
    for p in (p1, p2, p3, p4):
        print(" -", p)


if __name__ == "__main__":
    main()
