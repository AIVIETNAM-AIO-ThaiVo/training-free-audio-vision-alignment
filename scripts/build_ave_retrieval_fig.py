from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "outputs" / "paper_metrics"
OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "orange": "#D97757",
    "deep_orange": "#B85334",
    "sage": "#6E9C82",
    "deep_sage": "#457359",
    "blue": "#5B7FA6",
    "deep_blue": "#3B5E82",
    "ochre": "#D4A359",
    "plum": "#8E7AB5",
    "stone": "#A8A29E",
    "peach": "#F5D5C0",
    "linen": "#F7F5F0",
    "grid": "#EAE7E1",
    "spine": "#C8C4BC",
    "black": "#000000",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.titlecolor": COLORS["black"],
        "axes.labelsize": 9.4,
        "axes.labelcolor": COLORS["black"],
        "text.color": COLORS["black"],
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.5,
        "xtick.color": COLORS["black"],
        "ytick.color": COLORS["black"],
        "axes.edgecolor": COLORS["spine"],
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "legend.frameon": True,
        "legend.facecolor": COLORS["linen"],
        "legend.edgecolor": "none",
        "legend.fontsize": 8.1,
        "legend.labelcolor": COLORS["black"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def check_overlaps(fig: plt.Figure, name: str) -> int:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overlaps = 0
    for idx, ax in enumerate(fig.axes):
        boxes = []
        leg = ax.get_legend()
        leg_bb = leg.get_window_extent(renderer) if leg is not None else None
        for txt in ax.texts:
            if not txt.get_visible() or not txt.get_text().strip():
                continue
            bb = (
                txt.get_bbox_patch().get_window_extent(renderer)
                if txt.get_bbox_patch() is not None
                else txt.get_window_extent(renderer)
            )
            bb = matplotlib.transforms.Bbox.from_extents(
                bb.x0 + 1.5, bb.y0 + 1.5, bb.x1 - 1.5, bb.y1 - 1.5
            )
            label = txt.get_text().strip().replace("\n", " ")[:32]
            if leg_bb is not None and bb.overlaps(leg_bb):
                overlaps += 1
                print(f"[OVERLAP][{name}][ax{idx}] '{label}' vs LEGEND")
            boxes.append((label, bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps += 1
                    print(f"[OVERLAP][{name}][ax{idx}] '{boxes[i][0]}' vs '{boxes[j][0]}'")
    print(f"[QA][{name}] Text overlap count: {overlaps}")
    return overlaps


def build_fig_ave_retrieval() -> int:
    apply_style()
    df = pd.read_csv(PAPER_DIR / "ave_benchmark_full.csv")
    sub = df[df["variant"] == "full+mean5"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.15), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.18, wspace=0.18)

    # =========================================================================
    # PANEL A: AVE Controlled Solver & Centering Comparison (N = 4,097)
    # =========================================================================
    ax1.grid(True, axis="y", color=COLORS["grid"], lw=0.75, zorder=0)
    ax1.set_axisbelow(True)
    ax1.axvspan(-0.45, 0.45, color=COLORS["linen"], alpha=0.95, zorder=0)
    ax1.axvspan(4.55, 5.45, color=COLORS["peach"], alpha=0.30, zorder=0)
    ax1.axvline(0.5, color=COLORS["spine"], ls="--", lw=1.1, zorder=2)

    def pick_row(section: str, solver: str, centering: str, k: int) -> pd.Series:
        m = (
            (sub["section"] == section)
            & (sub["solver"] == solver)
            & (sub["centering"] == centering)
            & (sub["k"] == k)
        )
        return sub[m].iloc[0]

    items_a = [
        ("OLS 512-d\n(Mod. Zero)", pick_row("full_sweep", "OLS", "modality_mean_zero", 512)),
        ("OP 512-d\n(Uncentered)", pick_row("full_sweep", "Orthogonal Procrustes", "uncentered", 512)),
        ("OP 512-d\n(Anchor Mean)", pick_row("full_sweep", "Orthogonal Procrustes", "anchor_mean", 512)),
        ("OP 512-d\n(Mod. Zero)", pick_row("full_sweep", "Orthogonal Procrustes", "modality_mean_zero", 512)),
        ("OP PCA-128\n(Mod. Zero)", pick_row("pca_sweep", "Orthogonal Procrustes", "modality_mean_kspace", 128)),
        ("OP PCA-192\n(Mod. Zero)", pick_row("pca_sweep", "Orthogonal Procrustes", "modality_mean_kspace", 192)),
    ]

    xa = np.arange(len(items_a))
    w = 0.36
    a2i_a = [r["a2i_map"] * 100.0 for _, r in items_a]
    i2a_a = [r["i2a_map"] * 100.0 for _, r in items_a]

    b1 = ax1.bar(xa - w / 2, a2i_a, width=w, color=COLORS["orange"], edgecolor="none", label="A2I mAP (%)", zorder=3)
    b2 = ax1.bar(xa + w / 2, i2a_a, width=w, color=COLORS["sage"], edgecolor="none", label="I2A mAP (%)", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0, v + 0.07,
                f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, color=COLORS["black"], zorder=6,
            )

    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for lbl, _ in items_a], fontsize=8.0)
    ax1.set_ylim(0, 4.35)
    ax1.set_yticks([0, 1, 2, 3, 4])
    ax1.set_ylabel("Retrieval mAP (%) on 4,097 AVE Clips")
    ax1.set_title("A. AVE Controlled Solver & Centering Comparison (N = 4,097)", loc="left", pad=10)
    ax1.legend(loc="upper left", ncol=2, framealpha=0.96)

    # =========================================================================
    # PANEL B: AVE PCA-k Subspace Sweep (k in [16..512], Modality Zero-Mean)
    # =========================================================================
    ax2.grid(True, axis="both", color=COLORS["grid"], lw=0.75, zorder=0)
    ax2.set_axisbelow(True)
    ax2.axvspan(96, 192, color=COLORS["peach"], alpha=0.25, zorder=0)
    ax2.axvline(192, color=COLORS["deep_orange"], ls=":", lw=1.3, zorder=2)

    pca_df = sub[sub["section"] == "pca_sweep"].copy()
    op_pca = pca_df[pca_df["solver"] == "Orthogonal Procrustes"].sort_values("k")
    ols_pca = pca_df[pca_df["solver"] == "OLS"].sort_values("k")

    ax2.plot(op_pca["k"], op_pca["a2i_map"] * 100.0, color=COLORS["orange"], marker="o", ls="-", lw=2.2, ms=5.3, mec="#FFFFFF", mew=0.5, label="OP A2I mAP (%)", zorder=4)
    ax2.plot(op_pca["k"], op_pca["i2a_map"] * 100.0, color=COLORS["sage"], marker="^", ls="-", lw=2.2, ms=5.4, mec="#FFFFFF", mew=0.5, label="OP I2A mAP (%)", zorder=4)
    ax2.plot(ols_pca["k"], ols_pca["a2i_map"] * 100.0, color=COLORS["blue"], marker="s", ls="--", lw=1.9, ms=4.8, mec="#FFFFFF", mew=0.5, label="OLS A2I mAP (%)", zorder=3)
    ax2.plot(ols_pca["k"], ols_pca["i2a_map"] * 100.0, color=COLORS["plum"], marker="D", ls="--", lw=1.8, ms=4.5, mec="#FFFFFF", mew=0.5, label="OLS I2A mAP (%)", zorder=3)

    ols_512_a2i = ols_pca[ols_pca["k"] == 512]["a2i_map"].values[0] * 100.0
    ols_512_i2a = ols_pca[ols_pca["k"] == 512]["i2a_map"].values[0] * 100.0
    ax2.annotate(
        f"OLS 512-d collapse\n({ols_512_a2i:.2f}% / {ols_512_i2a:.2f}% mAP)",
        xy=(506, max(ols_512_a2i, ols_512_i2a) + 0.05),
        xytext=(318, 0.72),
        ha="left", va="center", fontsize=7.9, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=COLORS["linen"], edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=COLORS["black"], lw=1.05, shrinkA=4, shrinkB=2),
        zorder=6,
    )

    ax2.set_xlim(0, 535)
    ax2.set_xticks([16, 64, 128, 192, 256, 384, 512])
    ax2.set_ylim(0, 4.35)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_xlabel("PCA Subspace Dimension $k$")
    ax2.set_ylabel("Retrieval mAP (%) on 4,097 AVE Clips")
    ax2.set_title("B. AVE PCA-$k$ Subspace Sweep (Modality Zero-Mean)", loc="left", pad=10)
    ax2.legend(loc="lower left", ncol=2, framealpha=0.96)

    ov = check_overlaps(fig, "fig_exp9_ave_retrieval")
    fig.savefig(OUT_DIR / "fig_exp9_ave_retrieval.png", dpi=300, facecolor="#FFFFFF")
    fig.savefig(OUT_DIR / "fig_exp9_ave_retrieval.pdf", facecolor="#FFFFFF")
    plt.close(fig)
    return ov


if __name__ == "__main__":
    ov = build_fig_ave_retrieval()
    print(f"DONE fig_exp9_ave_retrieval | overlaps={ov}")
