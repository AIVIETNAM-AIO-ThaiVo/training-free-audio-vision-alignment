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
    "sage": "#6E9C82",
    "blue": "#5B7FA6",
    "ochre": "#D4A359",
    "stone": "#A8A29E",
    "peach": "#F5D5C0",
    "pastel_sage": "#CFE3D6",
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
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.titlecolor": COLORS["black"],
        "axes.labelsize": 9.6,
        "axes.labelcolor": COLORS["black"],
        "text.color": COLORS["black"],
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.6,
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
        "legend.fontsize": 8.5,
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
        for txt in ax.texts:
            if not txt.get_visible() or not txt.get_text().strip():
                continue
            bb = txt.get_bbox_patch().get_window_extent(renderer) if txt.get_bbox_patch() is not None else txt.get_window_extent(renderer)
            bb = matplotlib.transforms.Bbox.from_extents(bb.x0 + 1.5, bb.y0 + 1.5, bb.x1 - 1.5, bb.y1 - 1.5)
            boxes.append((txt.get_text().strip().replace("\n", " ")[:28], bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps += 1
                    print(f"[OVERLAP][{name}][ax{idx}] '{boxes[i][0]}' vs '{boxes[j][0]}'")
    print(f"[QA][{name}] Text overlap count: {overlaps}")
    return overlaps


def main() -> None:
    apply_style()
    df = pd.read_csv(PAPER_DIR / "ols_vs_procrustes_5000.csv")

    def get_row(method_name: str) -> pd.Series:
        return df[df["method"] == method_name].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.4), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.79, bottom=0.17, wspace=0.17)

    panels = [
        (
            axes[0], "a2i",
            "A. Audio → Image Retrieval (5,000 Flickr-SoundNet Pairs)",
            [
                ("OLS\nUncent.", "OLS | uncentered (512d)"),
                ("OLS\nMod. 512d", "OLS | modality_mean_zero (512d)"),
                ("OLS\nPCA-128", "OLS | PCA-128 (Modality Mean, k-space)"),
                ("OP\nUncent.", "Orthogonal Procrustes | uncentered (512d)"),
                ("OP\nAnchor", "Orthogonal Procrustes | anchor_mean_readd (512d)"),
                ("OP\nMod. 512d", "Orthogonal Procrustes | modality_mean_zero (512d)"),
                ("OP\nPCA-128", "Orthogonal Procrustes | PCA-128 (Modality Mean, k-space)"),
            ],
            4.55,
            r"512-d OLS collapses" + "\n" + r"($\|W\|_2 = 308.5$, $369\times$ MSE)",
            "Best A2I: OP PCA-128\n(2.96% mAP, 3.32% R@5)",
        ),
        (
            axes[1], "i2a",
            "B. Image → Audio Retrieval (5,000 Flickr-SoundNet Pairs)",
            [
                ("OLS\nUncent.", "OLS | uncentered (512d)"),
                ("OLS\nMod. 512d", "OLS | modality_mean_zero (512d)"),
                ("OLS\nPCA-192", "OLS | PCA-192 (Modality Mean, k-space)"),
                ("OP\nUncent.", "Orthogonal Procrustes | uncentered (512d)"),
                ("OP\nAnchor", "Orthogonal Procrustes | anchor_mean_readd (512d)"),
                ("OP\nMod. 512d", "Orthogonal Procrustes | modality_mean_zero (512d)"),
                ("OP\nPCA-192", "Orthogonal Procrustes | PCA-192 (Modality Mean, k-space)"),
            ],
            4.95,
            "512-d OLS collapses\nto random chance (~0.20%)",
            "Best I2A: OP 512-d / PCA-192\n(3.22% mAP, 3.76% R@5)",
        ),
    ]

    for ax, prefix, title, items, ymax, ols_note, op_note in panels:
        ax.grid(True, axis="y", color=COLORS["grid"], linewidth=0.75, zorder=0)
        x = np.arange(len(items))
        w = 0.255

        # Subtle editorial shading: OLS collapse zone (0..1) and best OP regime (5..6)
        ax.axvspan(-0.46, 1.46, color=COLORS["linen"], alpha=0.95, zorder=0)
        ax.axvspan(4.54, 6.46, color=COLORS["peach"], alpha=0.30, zorder=0)
        ax.axvline(2.5, color=COLORS["spine"], ls="--", lw=1.15, zorder=2)

        r1 = [get_row(m)[f"{prefix}_r1"] * 100.0 for _, m in items]
        r5 = [get_row(m)[f"{prefix}_r5"] * 100.0 for _, m in items]
        mp = [get_row(m)[f"{prefix}_map"] * 100.0 for _, m in items]

        b1 = ax.bar(x - w, r1, width=w, color=COLORS["ochre"], edgecolor="none", label="Recall@1 (%)", zorder=3)
        b2 = ax.bar(x, r5, width=w, color=COLORS["blue"], edgecolor="none", label="Recall@5 (%)", zorder=3)
        b3 = ax.bar(x + w, mp, width=w, color=COLORS["orange"], edgecolor="none", label="mAP (%)", zorder=3)

        for bars in (b1, b2, b3):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + ymax * 0.016,
                    f"{val:.2f}",
                    ha="center", va="bottom", fontsize=7.3, color=COLORS["black"], zorder=6,
                )

        # Clean inline callout pills in upper whitespace (zero bar collision)
        ax.text(
            0.50, ymax * 0.72, ols_note,
            ha="center", va="center", fontsize=8.0, color=COLORS["black"],
            bbox=dict(boxstyle="round,pad=0.34", facecolor=COLORS["linen"], edgecolor="none"),
            zorder=6,
        )
        ax.text(
            5.50, ymax * 0.90, op_note,
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=COLORS["black"],
            bbox=dict(boxstyle="round,pad=0.34", facecolor=COLORS["pastel_sage"], edgecolor="none"),
            zorder=6,
        )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in items])
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Retrieval Score (%)")
        ax.set_title(title, loc="left", pad=10)
        ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.0))

    fig.suptitle(
        "Controlled Linear-Algebraic Benchmark: OLS vs. Orthogonal Procrustes & Centering Ablation",
        fontsize=13.2, fontweight="bold", color=COLORS["black"], y=0.95,
    )
    fig.text(
        0.5, 0.875,
        "Identical 10,192 text anchors and 5,000 Flickr-SoundNet gallery  |  Isometric Procrustes + Modality-Mean centering lifts A2I mAP >12× over 512-d OLS",
        ha="center", va="center", fontsize=9.0, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.34", facecolor=COLORS["linen"], edgecolor="none"),
    )

    overlaps = check_overlaps(fig, "fig_exp3_ols_vs_op_controlled")
    out_png = OUT_DIR / "fig_exp3_ols_vs_op_controlled.png"
    out_pdf = OUT_DIR / "fig_exp3_ols_vs_op_controlled.pdf"
    fig.savefig(out_png, dpi=300, facecolor="#FFFFFF")
    fig.savefig(out_pdf, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_png.name} and {out_pdf.name} (overlaps={overlaps})")


if __name__ == "__main__":
    main()
