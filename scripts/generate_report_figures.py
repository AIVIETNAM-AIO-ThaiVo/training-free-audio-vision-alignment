from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Circle
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "outputs" / "paper_metrics"
BIDIR_DIR = ROOT / "outputs" / "bidirectional"
EMB_DIR = ROOT / "outputs" / "embeddings"
KRUN_OUT = ROOT / ".krun" / "jobs" / "20261202-045715-57703d" / "output" / "krun_outputs" / "outputs"
OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Mandatory Anthropic Editorial Infographic Style + Pure Black Text (#000000)
# ---------------------------------------------------------------------------
COLORS = {
    "orange": "#D97757",       # Burnt Orange (primary highlight / OP A2I)
    "sage": "#6E9C82",         # Soft Sage (secondary / CLIP / I2A)
    "blue": "#5B7FA6",         # Slate Blue (OP I2A / CLAP / Ridge)
    "plum": "#8E7AB5",         # Muted Plum (Calibration / CORAL)
    "ochre": "#D4A359",        # Warm Ochre (R@1 / secondary accent)
    "stone": "#A8A29E",        # Warm Stone (OLS / muted baseline)
    "peach": "#F5D5C0",        # Pastel Peach
    "pastel_sage": "#CFE3D6",  # Pastel Sage
    "pastel_blue": "#D6E4F0",  # Pastel Blue
    "pastel_plum": "#E6E0F0",  # Pastel Plum
    "linen": "#F7F5F0",        # Warm Linen
    "grid": "#EAE7E1",         # Subtle gridline
    "spine": "#C8C4BC",        # Thin axis spine
    "black": "#000000",        # Pure black text
    "arrow": "#5C5C5C",        # Clean dark gray arrow
    "deep_orange": "#B85334",  # Darker orange for high-contrast line/arrow
    "deep_blue": "#3D6085",    # Darker slate blue
    "deep_sage": "#4A7A60",    # Darker sage
}


def apply_editorial_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": COLORS["black"],
        "axes.labelsize": 9.5,
        "axes.labelcolor": COLORS["black"],
        "text.color": COLORS["black"],
        "xtick.labelsize": 8.5,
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
        "legend.fontsize": 8.3,
        "legend.labelcolor": COLORS["black"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["spine"])
    ax.spines["bottom"].set_color(COLORS["spine"])
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors=COLORS["black"], which="both", width=0.8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=COLORS["grid"], linewidth=0.75, zorder=0)
    else:
        ax.grid(False)


def check_text_overlaps(fig: plt.Figure, fig_name: str, shrink_px: float = 1.5) -> int:
    """Programmatic bounding-box overlap check across ax.texts & fig.texts."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overlaps = 0

    def get_bb(txt):
        if txt.get_bbox_patch() is not None:
            bb = txt.get_bbox_patch().get_window_extent(renderer=renderer)
        else:
            bb = txt.get_window_extent(renderer=renderer)
        return bb.expanded(1.0, 1.0).shrunk(0.0, 0.0) if shrink_px == 0 else matplotlib.transforms.Bbox.from_extents(
            bb.x0 + shrink_px, bb.y0 + shrink_px, bb.x1 - shrink_px, bb.y1 - shrink_px
        )

    # Check per-axes text collisions (annotations, bar labels, etc.)
    for idx, ax in enumerate(fig.axes):
        boxes = []
        for txt in ax.texts:
            if not txt.get_visible() or not txt.get_text().strip():
                continue
            bb = get_bb(txt)
            if bb.width <= 0 or bb.height <= 0:
                continue
            boxes.append((txt.get_text().strip().replace("\n", " ")[:32], bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps += 1
                    print(f"[OVERLAP][{fig_name}][ax{idx}] '{boxes[i][0]}' vs '{boxes[j][0]}'")

    # Check figure-level texts against each other
    fig_boxes = []
    for txt in fig.texts:
        if not txt.get_visible() or not txt.get_text().strip():
            continue
        bb = get_bb(txt)
        if bb.width > 0 and bb.height > 0:
            fig_boxes.append((txt.get_text().strip().replace("\n", " ")[:32], bb))
    for i in range(len(fig_boxes)):
        for j in range(i + 1, len(fig_boxes)):
            if fig_boxes[i][1].overlaps(fig_boxes[j][1]):
                overlaps += 1
                print(f"[OVERLAP][{fig_name}][fig] '{fig_boxes[i][0]}' vs '{fig_boxes[j][0]}'")

    print(f"[QA][{fig_name}] Text overlap count: {overlaps}")
    return overlaps


def save_fig(fig: plt.Figure, stem: str, save_pdf: bool = True, dpi: int = 300) -> int:
    overlaps = check_text_overlaps(fig, stem)
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(png_path, dpi=dpi, facecolor="#FFFFFF")
    if save_pdf:
        pdf_path = OUT_DIR / f"{stem}.pdf"
        fig.savefig(pdf_path, facecolor="#FFFFFF")
    plt.close(fig)
    return overlaps


def l2_norm(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


# ---------------------------------------------------------------------------
# FIGURE 1: Pipeline Diagram (mirroring report/figures/fig_pipeline.drawio)
# ---------------------------------------------------------------------------
def generate_fig_pipeline() -> int:
    fig, ax = plt.subplots(figsize=(12.2, 6.7))
    ax.set_xlim(0, 1020)
    ax.set_ylim(565, 0)  # y-down to match Draw.io coordinates exactly
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)

    def draw_box(x, y, w, h, facecolor, rounding=12, zorder=2):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            facecolor=facecolor,
            edgecolor="none",
            zorder=zorder,
        )
        ax.add_patch(patch)

    def draw_lines(cx, cy, lines, zorder=5):
        """Render multi-line centered text with per-line styling, all pure black #000000."""
        total_h = sum(line[3] for line in lines)
        curr_y = cy - total_h / 2.0
        for text, size, weight, lh in lines:
            ax.text(
                cx, curr_y + lh / 2.0, text,
                ha="center", va="center",
                fontsize=size, fontweight=weight,
                color=COLORS["black"], zorder=zorder,
            )
            curr_y += lh

    def draw_ortho_arrow(pts, color=COLORS["arrow"], lw=1.6, ls="-", zorder=4):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_joinstyle="round", zorder=zorder)
        arr = FancyArrowPatch(
            pts[-2], pts[-1],
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            color=color, lw=lw, linestyle=ls,
            shrinkA=0, shrinkB=0, zorder=zorder,
        )
        ax.add_patch(arr)

    # Phase background panels
    draw_box(25, 22, 970, 226, COLORS["linen"], rounding=14, zorder=1)
    draw_box(25, 294, 970, 248, COLORS["linen"], rounding=14, zorder=1)

    # Phase headers
    ax.text(
        46, 46,
        "PHASE 1 — ZERO-SHOT TEXT-ANCHOR BRIDGE FITTING (NO PAIRED AUDIO-IMAGE DATA)",
        ha="left", va="center", fontsize=10.5, fontweight="bold", color=COLORS["black"], zorder=5,
    )
    ax.text(
        46, 318,
        "PHASE 2 — INDUCTIVE CONE-OFFSET CALIBRATION & BIDIRECTIONAL RETRIEVAL",
        ha="left", va="center", fontsize=10.5, fontweight="bold", color=COLORS["black"], zorder=5,
    )

    # Phase 1 boxes
    draw_box(46, 92, 168, 122, "#EAE6DF", rounding=11, zorder=2)
    draw_lines(46 + 84, 92 + 61, [
        ("Basic Text Anchors", 10.0, "bold", 24),
        ("N = 10,192 captions", 9.3, "normal", 22),
        ("(Shared semantic concepts)", 8.4, "normal", 20),
    ])

    draw_box(256, 78, 192, 64, COLORS["pastel_blue"], rounding=11, zorder=2)
    draw_lines(256 + 96, 78 + 32, [
        ("Frozen CLAP Text", 10.0, "bold", 22),
        (r"$X_{\mathrm{txt}} \in \mathbb{R}^{N \times 512}$ (L2-norm)", 8.8, "normal", 20),
    ])

    draw_box(256, 162, 192, 64, COLORS["pastel_sage"], rounding=11, zorder=2)
    draw_lines(256 + 96, 162 + 32, [
        ("Frozen CLIP Text", 10.0, "bold", 22),
        (r"$Y_{\mathrm{txt}} \in \mathbb{R}^{N \times 512}$ (L2-norm)", 8.8, "normal", 20),
    ])

    draw_box(492, 86, 208, 132, "#F6DEC9", rounding=11, zorder=2)
    draw_lines(492 + 104, 86 + 66, [
        ("Centering & PCA-k Basis", 10.0, "bold", 24),
        (r"Subtract $\mu_{X_t}, \mu_{Y_t}$", 9.0, "normal", 22),
        (r"Top-$k$ SVD bases $V_{x,k}, V_{y,k}$", 9.0, "normal", 22),
        ("(Prunes anisotropic noise tail)", 8.3, "normal", 20),
    ])

    draw_box(744, 86, 230, 132, "#F2C2AC", rounding=11, zorder=2)
    draw_lines(744 + 115, 86 + 66, [
        ("Closed-Form Linear Bridge", 10.0, "bold", 24),
        (r"• Orth. Procrustes: $W_{\mathrm{OP}} = U V^\top$", 8.8, "normal", 22),
        (r"• Least Squares: $W_{\mathrm{OLS}} = X^+ Y$", 8.8, "normal", 22),
        ("Isometric rotation preserves cosine", 8.5, "bold", 20),
    ])

    # Phase 2 boxes
    draw_box(46, 354, 178, 146, COLORS["pastel_plum"], rounding=11, zorder=2)
    draw_lines(46 + 89, 354 + 73, [
        ("Unlabeled Calibration", 10.0, "bold", 24),
        (r"$N_{\mathrm{cal}} = 1{,}000$ disjoint items", 9.0, "normal", 22),
        ("(Zero pair supervision)", 8.4, "normal", 20),
        (r"Estimate $\hat{\mu}_{X_a}, \hat{\mu}_{Y_i}$", 9.0, "normal", 22),
    ])

    draw_box(264, 350, 184, 68, COLORS["pastel_blue"], rounding=11, zorder=2)
    draw_lines(264 + 92, 350 + 34, [
        ("Frozen CLAP Audio", 10.0, "bold", 22),
        (r"Test $X_{\mathrm{aud}} \in \mathbb{R}^{M \times 512}$", 8.8, "normal", 20),
    ])

    draw_box(264, 434, 184, 68, COLORS["pastel_sage"], rounding=11, zorder=2)
    draw_lines(264 + 92, 434 + 34, [
        ("Frozen CLIP Image", 10.0, "bold", 22),
        (r"Test $Y_{\mathrm{img}} \in \mathbb{R}^{M \times 512}$", 8.8, "normal", 20),
    ])

    draw_box(492, 354, 228, 146, "#F6DEC9", rounding=11, zorder=2)
    draw_lines(492 + 114, 354 + 73, [
        ("Modality-Gap Removal & Map", 9.9, "bold", 24),
        (r"$\tilde{A} = (X_{\mathrm{aud}} - \hat{\mu}_{X_a}) V_{x,k} W^*$", 8.9, "normal", 23),
        (r"$\tilde{I} = (Y_{\mathrm{img}} - \hat{\mu}_{Y_i}) V_{y,k}$", 8.9, "normal", 23),
        ("(Removes encoder cone offsets)", 8.3, "normal", 20),
    ])

    draw_box(764, 354, 210, 146, COLORS["pastel_sage"], rounding=11, zorder=2)
    draw_lines(764 + 105, 354 + 73, [
        ("Bidirectional Retrieval", 10.0, "bold", 24),
        ("L2-Normalized Cosine Sim", 9.0, "normal", 22),
        ("Audio → Image & Image → Audio", 8.7, "normal", 22),
        ("Metrics: R@1, R@5, mAP", 8.8, "bold", 21),
    ])

    # Phase 1 orthogonal arrows
    draw_ortho_arrow([(214, 110), (256, 110)])
    draw_ortho_arrow([(214, 194), (256, 194)])
    draw_ortho_arrow([(448, 110), (492, 110)])
    draw_ortho_arrow([(448, 194), (492, 194)])
    draw_ortho_arrow([(700, 152), (744, 152)])

    # Phase 2 orthogonal arrows
    draw_ortho_arrow([(448, 384), (492, 384)])
    draw_ortho_arrow([(448, 468), (492, 468)])
    draw_ortho_arrow([(720, 427), (764, 427)])

    # Calibration centroid dashed arrow along bottom of Phase 2
    draw_ortho_arrow(
        [(135, 500), (135, 526), (576, 526), (576, 500)],
        color=COLORS["plum"], lw=1.6, ls="--", zorder=4,
    )
    ax.text(
        355, 526, r"$\hat{\mu}_{X_a}, \hat{\mu}_{Y_i}$",
        ha="center", va="center", fontsize=8.8, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none"),
        zorder=6,
    )

    # Cross-phase dashed arrow: V_{x,k}, V_{y,k}
    draw_ortho_arrow(
        [(580, 218), (580, 354)],
        color=COLORS["orange"], lw=1.7, ls="--", zorder=4,
    )
    ax.text(
        580, 271, r"$V_{x,k}, V_{y,k}$",
        ha="center", va="center", fontsize=8.8, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none"),
        zorder=6,
    )

    # Cross-phase dashed arrow: Transfer W*
    draw_ortho_arrow(
        [(859, 218), (859, 271), (674, 271), (674, 354)],
        color=COLORS["orange"], lw=1.9, ls="--", zorder=4,
    )
    ax.text(
        772, 271, r"Transfer $W^*$",
        ha="center", va="center", fontsize=9.0, fontweight="bold", color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none"),
        zorder=6,
    )

    return save_fig(fig, "fig_pipeline", save_pdf=True, dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 2: Method Diagram — OLS vs Orthogonal Procrustes (2 Panels)
# ---------------------------------------------------------------------------
def generate_fig_method_ols_vs_procrustes() -> int:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.14, wspace=0.24)

    # --- Panel A: Geometric Intuition in 2D ---
    ax1.set_facecolor("#FFFFFF")
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.50, 2.45)
    ax1.set_ylim(-1.35, 2.00)
    style_ax(ax1, grid_axis="both")

    # Unit circle reference
    unit_circle = Circle((0, 0), 1.0, fill=False, edgecolor=COLORS["stone"], lw=1.2, ls="--", zorder=1)
    ax1.add_patch(unit_circle)

    # Anisotropic source cone (elongated along v1, narrow sigma_min along v2)
    src_ang = 25.0  # degrees
    src_cone = Ellipse(
        (0.55, 0.26), width=0.96, height=0.22, angle=src_ang,
        facecolor=COLORS["pastel_blue"], edgecolor=COLORS["blue"], lw=1.3, alpha=0.80, zorder=2,
    )
    ax1.add_patch(src_cone)
    # Target cone (rotated by ~75 deg)
    tgt_ang = 100.0
    tgt_cone = Ellipse(
        (-0.14, 0.62), width=0.96, height=0.28, angle=tgt_ang,
        facecolor=COLORS["pastel_sage"], edgecolor=COLORS["sage"], lw=1.3, alpha=0.80, zorder=2,
    )
    ax1.add_patch(tgt_cone)

    # Source points inside cone
    rng = np.random.default_rng(7)
    t_pts = rng.normal(0, 0.22, size=18)
    n_pts = rng.normal(0, 0.035, size=18)
    th_s = np.deg2rad(src_ang)
    R_s = np.array([[np.cos(th_s), -np.sin(th_s)], [np.sin(th_s), np.cos(th_s)]])
    src_pts = (R_s @ np.vstack([t_pts, n_pts])).T + np.array([0.55, 0.26])
    ax1.scatter(src_pts[:, 0], src_pts[:, 1], s=18, color=COLORS["blue"], alpha=0.75, zorder=3)

    # Out-of-domain audio test sample with small shift along minor axis v2
    x_test = np.array([0.42, 0.56])
    ax1.scatter([x_test[0]], [x_test[1]], s=75, color=COLORS["black"], marker="D", zorder=5)
    ax1.annotate(
        r"OOD Audio Sample" + "\n" + r"(small shift along $v_2$)",
        xy=(x_test[0], x_test[1]), xytext=(0.30, -0.92),
        fontsize=8.0, color=COLORS["black"],
        arrowprops=dict(arrowstyle="->", color=COLORS["black"], lw=1.1, connectionstyle="arc3,rad=0.16"),
        zorder=6,
    )

    # Orthogonal Procrustes mapped point (rigid isometric rotation -> stays on unit circle / target cone)
    rot_ang = np.deg2rad(75.0)
    R_op = np.array([[np.cos(rot_ang), -np.sin(rot_ang)], [np.sin(rot_ang), np.cos(rot_ang)]])
    y_op = R_op @ x_test
    ax1.scatter([y_op[0]], [y_op[1]], s=95, color=COLORS["sage"], edgecolor=COLORS["black"], linewidth=1.0, zorder=5)
    # Curved rotation arrow from x_test to y_op
    arr_op = FancyArrowPatch(
        (x_test[0] - 0.03, x_test[1] + 0.05), (y_op[0] + 0.05, y_op[1] + 0.02),
        connectionstyle="arc3,rad=0.35", arrowstyle="-|>,head_length=6,head_width=3.5",
        color=COLORS["deep_sage"], lw=1.9, zorder=4,
    )
    ax1.add_patch(arr_op)
    ax1.text(
        -1.44, 1.46,
        "Orthogonal Procrustes\n" + r"$W_{\mathrm{OP}} = U V^\top$" + "\n" + r"Rigid isometry ($s_k \equiv 1$)" + "\nPreserves unit circle & cos",
        fontsize=7.9, color=COLORS["black"], ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor=COLORS["pastel_sage"], edgecolor="none"),
        zorder=6,
    )

    # OLS mapped point (severe shear + radial blow-up along v2 where 1/sigma_min >> 1)
    y_ols = np.array([2.06, 1.38])
    ax1.scatter([y_ols[0]], [y_ols[1]], s=105, color=COLORS["orange"], marker="X", edgecolor=COLORS["black"], linewidth=0.8, zorder=5)
    arr_ols = FancyArrowPatch(
        (x_test[0] + 0.05, x_test[1] + 0.03), (y_ols[0] - 0.08, y_ols[1] - 0.04),
        connectionstyle="arc3,rad=-0.10", arrowstyle="-|>,head_length=6.5,head_width=3.8",
        color=COLORS["deep_orange"], lw=2.0, ls="--", zorder=4,
    )
    ax1.add_patch(arr_ols)
    ax1.text(
        0.48, 1.63,
        r"OLS ($W_{\mathrm{OLS}} = X^+ Y$)" + "\n" + r"Shear + blow-up $\propto \sigma_{\min}^{-1}$" + "\nDestroys cosine geometry",
        fontsize=7.9, color=COLORS["black"], ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor=COLORS["peach"], edgecolor="none"),
        zorder=6,
    )

    # Cone labels
    ax1.text(1.24, 0.14, "Anisotropic\nSource Cone\n" + r"($\sigma_1 \gg \sigma_2$)", fontsize=8.0, color=COLORS["black"], ha="left", va="center", zorder=6)
    ax1.text(-1.32, -0.45, "Target Cone\n(CLIP Space)", fontsize=8.0, color=COLORS["black"], ha="left", va="center", zorder=6)
    ax1.annotate(
        "", xy=(-0.22, 0.25), xytext=(-0.82, -0.25),
        arrowprops=dict(arrowstyle="->", color=COLORS["deep_sage"], lw=1.0), zorder=4,
    )
    ax1.text(-1.35, -1.20, r"Dashed circle: unit hypersphere $\mathbb{S}^{d-1}$", fontsize=7.8, color=COLORS["black"], zorder=6)

    ax1.set_title("A. Geometric Intuition: Shear Blow-Up vs. Isometric Rotation", pad=10, loc="left")
    ax1.set_xlabel("Principal semantic axis $v_1$")
    ax1.set_ylabel("Low-variance axis $v_2$")

    # --- Panel B: Empirical Singular Value Spectrum on Real 512-d Anchors ---
    anc = np.load(EMB_DIR / "anchor_embeddings.npz")
    X = anc["X_text"].astype(np.float64)
    Y = anc["Y_text"].astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    W_ols = np.linalg.pinv(Xc) @ Yc
    W_ridge = np.linalg.solve(Xc.T @ Xc + 1.0 * np.eye(512), Xc.T @ Yc)
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    W_op = U @ Vt

    s_ols = np.linalg.svd(W_ols, compute_uv=False)
    s_ridge = np.linalg.svd(W_ridge, compute_uv=False)
    s_op = np.linalg.svd(W_op, compute_uv=False)
    ranks = np.arange(1, 513)

    style_ax(ax2, grid_axis="both")
    ax2.axvspan(1, 128, color=COLORS["linen"], alpha=0.85, zorder=0)
    ax2.axvline(128, color=COLORS["stone"], ls=":", lw=1.1, zorder=2)

    ax2.plot(ranks, s_ols, color=COLORS["orange"], lw=2.2, label=r"OLS ($\lambda = 0$): $\|W_{\mathrm{OLS}}\|_2 = 308.5$", zorder=4)
    ax2.plot(ranks, s_ridge, color=COLORS["blue"], lw=2.0, ls="-", label=r"Ridge ($\lambda = 1.0$): $\|W_{\mathrm{Ridge}}\|_2 = 2.90$", zorder=4)
    ax2.plot(ranks, s_op, color=COLORS["sage"], lw=2.4, ls="-", label=r"Orth. Procrustes: $s_k(W_{\mathrm{OP}}) \equiv 1.00$", zorder=5)

    ax2.set_yscale("log")
    ax2.set_xlim(1, 512)
    ax2.set_ylim(2e-7, 1.5e3)
    ax2.set_xlabel(r"Singular value rank $k \in [1, 512]$")
    ax2.set_ylabel(r"Singular value $s_k(W)$ (log scale)")
    ax2.set_title("B. Empirical Bridge Singular Values (512-d Centered Anchors)", pad=10, loc="left")

    # Clean non-overlapping annotations
    ax2.annotate(
        "OLS spectral explosion\n" + r"$\|W_{\mathrm{OLS}}\|_2 = 308.5$, cond $= 6.2\times 10^6$" + "\n" + r"Test MSE blow-up: 368$\times$",
        xy=(1, s_ols[0]), xytext=(145, 95),
        fontsize=8.2, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor=COLORS["peach"], edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=COLORS["deep_orange"], lw=1.3, connectionstyle="arc3,rad=0.12"),
        zorder=6,
    )
    ax2.annotate(
        r"Flat isometry: $s_k(W_{\mathrm{OP}}) \equiv 1.00$" + "\n" + r"(cond $= 1.0$, zero noise amplification)",
        xy=(350, 1.0), xytext=(155, 4.0),
        fontsize=8.2, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor=COLORS["pastel_sage"], edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=COLORS["deep_sage"], lw=1.3),
        zorder=6,
    )
    ax2.text(
        64, 5e-7, "Top-128\n(99.1% CLAP var)",
        ha="center", va="bottom", fontsize=7.9, color=COLORS["black"], zorder=6,
    )
    ax2.legend(loc="lower left", bbox_to_anchor=(0.27, 0.03), frameon=True)

    fig.suptitle(
        "Why Orthogonal Procrustes Prevents Anisotropic Noise Explosion in 512-d Zero-Shot Alignment",
        fontsize=12.8, fontweight="bold", color=COLORS["black"], y=0.95,
    )
    return save_fig(fig, "fig_method_ols_vs_procrustes", save_pdf=True, dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 3: Exp 1 — Modality Gap Geometry (2x2 UMAP, 300 DPI PNG)
# ---------------------------------------------------------------------------
def get_or_compute_modality_aligned_umap(umap_npz: dict) -> np.ndarray:
    cache_path = PAPER_DIR / "umap_mapped_modality_zero.npy"
    if cache_path.exists():
        return np.load(cache_path)

    from umap import UMAP
    anc = np.load(EMB_DIR / "anchor_embeddings.npz")
    flk = np.load(EMB_DIR / "flickr_embeddings.npz")
    pair_idx = umap_npz["pair_sample_idx"]

    X_text = anc["X_text"].astype(np.float64)
    Y_text = anc["Y_text"].astype(np.float64)
    X_audio = flk["X_audio"].astype(np.float64)
    Y_image = flk["Y_image"].astype(np.float64)

    Xt_c = X_text - X_text.mean(axis=0, keepdims=True)
    Yt_c = Y_text - Y_text.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(Xt_c.T @ Yt_c, full_matrices=False)
    W_op = U @ Vt

    pred_zero = l2_norm((X_audio - X_audio.mean(axis=0, keepdims=True)) @ W_op)[pair_idx]
    tgt_zero = l2_norm(Y_image - Y_image.mean(axis=0, keepdims=True))[pair_idx]

    reducer = UMAP(
        n_components=2, n_neighbors=30, min_dist=0.15,
        metric="cosine", random_state=42, n_jobs=1,
    )
    coords = reducer.fit_transform(np.vstack([pred_zero, tgt_zero])).astype(np.float32)
    np.save(cache_path, coords)
    return coords


def generate_fig_exp1_modality_gap_geometry() -> int:
    umap_npz = dict(np.load(KRUN_OUT / "umap_and_spectra.npz"))
    with open(KRUN_OUT / "modality_gap_metrics.json", "r", encoding="utf-8") as f:
        gap_metrics = json.load(f)

    coords_mod_zero = get_or_compute_modality_aligned_umap(umap_npz)
    n_pair = len(umap_npz["pair_sample_idx"])

    clap_gap = gap_metrics["within_encoder_gaps"]["clap_audio_vs_text"]
    clip_gap = gap_metrics["within_encoder_gaps"]["clip_image_vs_text"]
    cm_anc = gap_metrics["cross_modal_mapped_gaps"]["centered_anchor"]
    cm_mod = gap_metrics["cross_modal_mapped_gaps"]["centered_modality_zero"]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.6))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.935, bottom=0.07, wspace=0.18, hspace=0.29)

    panels = [
        (
            axes[0, 0],
            umap_npz["umap_clap_gap_raw"],
            "A. Within-CLAP Space (Raw L2-Normalized)",
            f"Gap/Radius = {clap_gap['gap_to_radius_ratio']:.2f}  |  Centroid L2 = {clap_gap['centroid_l2_distance']:.3f}  (Disjoint Cones)",
            "CLAP Audio (Flickr, n=2,000)",
            "CLAP Text (Anchors, n=2,000)",
            COLORS["blue"],
            COLORS["orange"],
        ),
        (
            axes[0, 1],
            umap_npz["umap_clip_gap_raw"],
            "B. Within-CLIP Space (Raw L2-Normalized)",
            f"Gap/Radius = {clip_gap['gap_to_radius_ratio']:.2f}  |  Centroid L2 = {clip_gap['centroid_l2_distance']:.3f}  (Disjoint Cones)",
            "CLIP Image (Flickr, n=2,000)",
            "CLIP Text (Anchors, n=2,000)",
            COLORS["sage"],
            COLORS["plum"],
        ),
        (
            axes[1, 0],
            umap_npz["umap_mapped_centered_anchor"],
            "C. Cross-Modal Mapped Audio vs. CLIP Image (Anchor-Mean)",
            f"Gap/Radius = {cm_anc['gap_to_radius_ratio']:.2f}  |  Centroid L2 = {cm_anc['centroid_l2_distance']:.3f}  (Cones Still Disjoint)",
            "Mapped CLAP Audio (Anchor-Centered)",
            "Target CLIP Image",
            COLORS["blue"],
            COLORS["sage"],
        ),
        (
            axes[1, 1],
            coords_mod_zero,
            "D. Cross-Modal Mapped Audio vs. CLIP Image (Modality-Aligned)",
            f"Gap/Radius = {cm_mod['gap_to_radius_ratio']:.3f}  |  Centroid L2 = {cm_mod['centroid_l2_distance']:.3f}  (Centroids Aligned in 512-d)",
            "Mapped CLAP Audio (Modality-Centered)",
            "Target CLIP Image (Modality-Centered)",
            COLORS["blue"],
            COLORS["sage"],
        ),
    ]

    for ax, coords, title, subtitle, lbl_a, lbl_b, col_a, col_b in panels:
        style_ax(ax, grid_axis="both")
        pts_a = coords[:n_pair]
        pts_b = coords[n_pair:]
        ax.scatter(pts_a[:, 0], pts_a[:, 1], s=7, alpha=0.45, color=col_a, linewidths=0, label=lbl_a, zorder=3)
        ax.scatter(pts_b[:, 0], pts_b[:, 1], s=7, alpha=0.45, color=col_b, linewidths=0, label=lbl_b, zorder=3)

        # Centroid stars
        ca = pts_a.mean(axis=0)
        cb = pts_b.mean(axis=0)
        ax.scatter([ca[0]], [ca[1]], s=110, marker="*", color=col_a, edgecolor=COLORS["black"], lw=0.8, zorder=5)
        ax.scatter([cb[0]], [cb[1]], s=110, marker="*", color=col_b, edgecolor=COLORS["black"], lw=0.8, zorder=5)

        # Expand y-limits slightly for legend & subtitle pill
        ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
        yr = ymax - ymin
        ax.set_ylim(ymin - 0.08 * yr, ymax + 0.22 * yr)

        ax.set_title(title, pad=18, loc="left")
        ax.text(
            0.0, 1.015, subtitle, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8.3, color=COLORS["black"], zorder=6,
        )
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        leg = ax.legend(loc="upper right", markerscale=2.5, handletextpad=0.45, borderpad=0.4, framealpha=0.96)
        for lh in leg.legend_handles:
            lh.set_alpha(0.95)


    return save_fig(fig, "fig_exp1_modality_gap_geometry", save_pdf=False, dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 4: Exp 2 — Spectral Anisotropy & Maystre Procrustes Bounds (2 Panels)
# ---------------------------------------------------------------------------
def generate_fig_exp2_spectra_and_bounds() -> int:
    umap_npz = dict(np.load(KRUN_OUT / "umap_and_spectra.npz"))
    with open(KRUN_OUT / "modality_gap_metrics.json", "r", encoding="utf-8") as f:
        gap_metrics = json.load(f)
    df_b = pd.read_csv(PAPER_DIR / "procrustes_bounds.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.35))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.16, wspace=0.22)

    # --- Panel A: Normalized Eigenvalue Spectra (log-log) ---
    style_ax(ax1, grid_axis="both")
    ax1.axvspan(1, 128, color=COLORS["linen"], alpha=0.85, zorder=0)
    ax1.axvline(128, color=COLORS["deep_orange"], ls="--", lw=1.4, zorder=2)

    ranks = np.arange(1, 513)
    cs = gap_metrics["cone_stats"]
    curves = [
        ("eig_clap_text", f"CLAP Text (PR = {cs['clap_text_anchors']['effective_rank_pr']:.1f})", COLORS["orange"], "-", 2.2),
        ("eig_clap_audio", f"CLAP Audio (PR = {cs['clap_audio_flickr']['effective_rank_pr']:.1f})", COLORS["blue"], "-", 2.2),
        ("eig_clip_text", f"CLIP Text (PR = {cs['clip_text_anchors']['effective_rank_pr']:.1f})", COLORS["plum"], "--", 2.2),
        ("eig_clip_image", f"CLIP Image (PR = {cs['clip_image_flickr']['effective_rank_pr']:.1f})", COLORS["sage"], "-", 2.2),
    ]
    for key, label, col, ls, lw in curves:
        eig = np.maximum(umap_npz[key].astype(np.float64), 1e-10)
        ax1.plot(ranks, eig, color=col, ls=ls, lw=lw, label=label, zorder=4)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1, 512)
    ax1.set_ylim(1e-8, 0.45)
    ax1.set_xlabel("Principal component rank $k$ (log scale)")
    ax1.set_ylabel(r"Normalized eigenvalue $\lambda_k / \sum_j \lambda_j$ (log scale)")
    ax1.set_title("A. Embedding Spectral Anisotropy (512-d Covariance)", pad=10, loc="left")

    ax1.text(
        154, 0.08,
        "$k = 128$\n(99.1% CLAP var)",
        ha="left", va="center", fontsize=8.3, fontweight="bold", color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=COLORS["peach"], edgecolor="none"),
        zorder=6,
    )
    ax1.legend(loc="lower left", frameon=True)

    # --- Panel B: Maystre et al. (2025) Procrustes Error & Bounds ---
    flk = df_b[df_b["domain"] == "flickr_audio_image"].reset_index(drop=True)
    stages = [
        "Raw L2\n(512-d)",
        "Anchor-Cent.\n(512-d)",
        "Modality-Cent.\n(512-d)",
        "Modality-Cent.\n(PCA-128)",
    ]
    x = np.arange(len(stages))
    w = 0.25

    style_ax(ax2, grid_axis="y")
    ax2.axvspan(2.55, 3.45, color=COLORS["peach"], alpha=0.28, zorder=0)

    oracle = flk["emp_error_oracle"].values
    trans = flk["emp_error_transferred_W_op"].values
    eff_bnd = flk["bound_sqrt_2reff_delta"].values
    full_bnd = flk["bound_sqrt_2D_delta"].values

    b1 = ax2.bar(x - w, oracle, width=w, color=COLORS["sage"], edgecolor="none", label=r"Oracle Error $\mathcal{E}(Q^\star)$", zorder=3)
    b2 = ax2.bar(x, trans, width=w, color=COLORS["orange"], edgecolor="none", label=r"Transferred Bridge $\mathcal{E}(W_{\mathrm{OP}})$", zorder=3)
    b3 = ax2.bar(x + w, eff_bnd, width=w, color=COLORS["blue"], edgecolor="none", label=r"Eff. Subspace Bound $\sqrt{2 r_{\mathrm{eff}}}\,\delta$", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, val + 0.06,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, color=COLORS["black"], zorder=6,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(stages)
    ax2.set_ylim(0, 3.70)
    ax2.set_ylabel("Squared-L2 Alignment Error / Upper Bound")
    ax2.set_title("B. Maystre et al. (2025) Procrustes Bounds (Flickr-SoundNet)", pad=10, loc="left")
    ax2.legend(loc="upper right", frameon=True, framealpha=1.0)

    return save_fig(fig, "fig_exp2_spectra_and_bounds", save_pdf=True, dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 5: Exp 3 — Main Linear Benchmark & DL SOTA Comparison (2x2 Grid)
# ---------------------------------------------------------------------------
def generate_fig_exp3_main_benchmark_and_sota() -> int:
    df_lin = pd.read_csv(PAPER_DIR / "ols_vs_procrustes_5000.csv")
    df_dl = pd.read_csv(PAPER_DIR / "external_dl_baselines_soundnet.csv")

    def get_row(method_name: str) -> pd.Series:
        return df_lin[df_lin["method"] == method_name].iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6))
    fig.subplots_adjust(left=0.055, right=0.98, top=0.885, bottom=0.08, wspace=0.17, hspace=0.36)

    # --- Top Row: Linear-Algebraic Benchmark (OLS vs OP across 4 regimes) ---
    # Show 7 clean bars per panel: 3 OLS regimes + 4 OP regimes, each with R@1, R@5, mAP
    top_configs = [
        (
            axes[0, 0], "a2i",
            "A. Audio → Image: OLS vs. Orthogonal Procrustes (5,000 Gallery)",
            [
                ("OLS\nUncent.", "OLS | uncentered (512d)"),
                ("OLS\nMod. 512d", "OLS | modality_mean_zero (512d)"),
                ("OLS\nPCA-128", "OLS | PCA-128 (Modality Mean, k-space)"),
                ("OP\nUncent.", "Orthogonal Procrustes | uncentered (512d)"),
                ("OP\nAnchor", "Orthogonal Procrustes | anchor_mean_readd (512d)"),
                ("OP\nMod. 512d", "Orthogonal Procrustes | modality_mean_zero (512d)"),
                ("OP\nPCA-128", "Orthogonal Procrustes | PCA-128 (Modality Mean, k-space)"),
            ],
            4.45,
        ),
        (
            axes[0, 1], "i2a",
            "B. Image → Audio: OLS vs. Orthogonal Procrustes (5,000 Gallery)",
            [
                ("OLS\nUncent.", "OLS | uncentered (512d)"),
                ("OLS\nMod. 512d", "OLS | modality_mean_zero (512d)"),
                ("OLS\nPCA-192", "OLS | PCA-192 (Modality Mean, k-space)"),
                ("OP\nUncent.", "Orthogonal Procrustes | uncentered (512d)"),
                ("OP\nAnchor", "Orthogonal Procrustes | anchor_mean_readd (512d)"),
                ("OP\nMod. 512d", "Orthogonal Procrustes | modality_mean_zero (512d)"),
                ("OP\nPCA-192", "Orthogonal Procrustes | PCA-192 (Modality Mean, k-space)"),
            ],
            4.75,
        ),
    ]

    for ax, prefix, title, items, ymax in top_configs:
        style_ax(ax, grid_axis="y")
        x = np.arange(len(items))
        w = 0.25

        # Highlight OLS collapse zone & best OP bar
        ax.axvspan(-0.45, 1.45, color=COLORS["linen"], alpha=0.85, zorder=0)
        ax.axvspan(5.55, 6.45, color=COLORS["peach"], alpha=0.35, zorder=0)
        ax.axvline(2.5, color=COLORS["spine"], ls="--", lw=1.1, zorder=2)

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
                    bar.get_x() + bar.get_width() / 2.0, val + 0.06,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90,
                    color=COLORS["black"], zorder=6,
                )

        ax.text(
            0.5, ymax * 0.87, "OLS 512-d collapse\n(mAP 0.19–0.23%)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=COLORS["black"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="none"),
            zorder=6,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in items], fontsize=8.0)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Retrieval Score (%)")
        ax.set_title(title, pad=10, loc="left")
        ax.legend(loc="upper right", ncol=3, frameon=True, columnspacing=0.9, handletextpad=0.4)

    # --- Bottom Row: Training-Free OP vs Supervised/Contrastive DL Baselines ---
    # Plot 5 comparable models on linear axis; show Bind & Conquer as upper-bound reference card
    dl_main = df_dl[df_dl["model"] != "Bind & Conquer"].reset_index(drop=True)
    bc = df_dl[df_dl["model"] == "Bind & Conquer"].iloc[0]

    op128 = get_row("Orthogonal Procrustes | PCA-128 (Modality Mean, k-space)")
    op192 = get_row("Orthogonal Procrustes | PCA-192 (Modality Mean, k-space)")

    bot_configs = [
        (
            axes[1, 0], "a2i",
            "C. Audio → Image vs. Deep Learning Baselines (Flickr-SoundNet)",
            "Ours: OP\nPCA-128\n(0 pairs)",
            (op128["a2i_r1"] * 100, op128["a2i_r5"] * 100, op128["a2i_map"] * 100),
            12.8,
            f"Upper Ref. (Paired): Bind & Conquer\nR@1 = {bc['a2i_r1_pct']:.2f}%  |  R@5 = {bc['a2i_r5_pct']:.2f}%  |  mAP = {bc['a2i_map_pct']:.2f}%",
            "Ours beats Wav2CLIP, AudioCLIP,\nImg2Wav & C-MCR on A2I mAP (2.96%)",
        ),
        (
            axes[1, 1], "i2a",
            "D. Image → Audio vs. Deep Learning Baselines (Flickr-SoundNet)",
            "Ours: OP\nPCA-192\n(0 pairs)",
            (op192["i2a_r1"] * 100, op192["i2a_r5"] * 100, op192["i2a_map"] * 100),
            19.8,
            f"Upper Ref. (Paired): Bind & Conquer\nR@1 = {bc['i2a_r1_pct']:.2f}%  |  R@5 = {bc['i2a_r5_pct']:.2f}%  |  mAP = {bc['i2a_map_pct']:.2f}%",
            "Ours beats AudioCLIP (2.45%) &\nmatches Img2Wav (3.21%) on I2A mAP",
        ),
    ]

    short_names = {
        "Wav2CLIP": "Wav2CLIP\n(VGGSound)",
        "AudioCLIP": "AudioCLIP\n(AudioSet)",
        "Img2Wav (Base)": "Img2Wav\n(Paired A-V)",
        "C-MCR": "C-MCR\n(Text-Neural)",
    }

    for ax, prefix, title, ours_lbl, ours_vals, ymax, bc_text, insight_text in bot_configs:
        style_ax(ax, grid_axis="y")
        labels = [ours_lbl] + [short_names[m] for m in dl_main["model"]]
        r1 = [ours_vals[0]] + dl_main[f"{prefix}_r1_pct"].tolist()
        r5 = [ours_vals[1]] + dl_main[f"{prefix}_r5_pct"].tolist()
        mp = [ours_vals[2]] + dl_main[f"{prefix}_map_pct"].tolist()

        x = np.arange(len(labels))
        w = 0.25
        ax.axvspan(-0.45, 0.45, color=COLORS["peach"], alpha=0.38, zorder=0)

        b1 = ax.bar(x - w, r1, width=w, color=COLORS["ochre"], edgecolor="none", label="Recall@1 (%)", zorder=3)
        b2 = ax.bar(x, r5, width=w, color=COLORS["blue"], edgecolor="none", label="Recall@5 (%)", zorder=3)
        b3 = ax.bar(x + w, mp, width=w, color=COLORS["orange"], edgecolor="none", label="mAP (%)", zorder=3)

        for bars in (b1, b2, b3):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0, val + ymax * 0.015,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, color=COLORS["black"], zorder=6,
                )

        # Highlighted insight badge at top-left & Bind & Conquer upper reference at top-right
        ax.text(
            0.02, 0.96, insight_text, transform=ax.transAxes,
            ha="left", va="top", fontsize=8.0, fontweight="bold", color=COLORS["black"],
            bbox=dict(boxstyle="round,pad=0.32", facecolor=COLORS["pastel_sage"], edgecolor="none"),
            zorder=6,
        )
        ax.text(
            0.98, 0.96, bc_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=7.8, color=COLORS["black"],
            bbox=dict(boxstyle="round,pad=0.32", facecolor=COLORS["linen"], edgecolor="none"),
            zorder=6,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Retrieval Score (%)")
        ax.set_title(title, pad=10, loc="left")

    fig.suptitle(
        "Flickr-SoundNet Bidirectional Benchmark (5,000 Pairs): Linear Bridge Ablation & Deep Learning Comparison",
        fontsize=13.0, fontweight="bold", color=COLORS["black"], y=0.955,
    )
    return save_fig(fig, "fig_exp3_main_benchmark_and_sota", save_pdf=True, dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 6: Exp 4 — PCA-k Subspace Sweep & Inductive Calibration (2x2 Grid)
# ---------------------------------------------------------------------------
def generate_fig_exp4_pca_and_calibration() -> int:
    df_pca = pd.read_csv(PAPER_DIR / "ols_vs_procrustes_pca_k.csv")
    df_cal = pd.read_csv(PAPER_DIR / "ols_vs_procrustes_calsplit.csv")
    df_ncal = pd.read_csv(BIDIR_DIR / "calibration_ncal_sweep_bidir.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.08, wspace=0.20, hspace=0.32)

    # --- Panel A: PCA-k Sweep (mAP: OLS vs OP, A2I & I2A) ---
    ax = axes[0, 0]
    style_ax(ax, grid_axis="both")
    ax.axvspan(100, 210, color=COLORS["linen"], alpha=0.9, zorder=0)

    op = df_pca[df_pca["solver"] == "Orthogonal Procrustes"].sort_values("k")
    ols = df_pca[df_pca["solver"] == "OLS"].sort_values("k")

    ax.plot(op["k"], op["a2i_map"] * 100, "o-", color=COLORS["orange"], lw=2.2, ms=5.5, label="OP: Audio → Image (mAP)", zorder=4)
    ax.plot(op["k"], op["i2a_map"] * 100, "s-", color=COLORS["blue"], lw=2.2, ms=5.5, label="OP: Image → Audio (mAP)", zorder=4)
    ax.plot(ols["k"], ols["a2i_map"] * 100, "o--", color=COLORS["ochre"], lw=1.7, ms=4.5, label="OLS: Audio → Image (mAP)", zorder=3)
    ax.plot(ols["k"], ols["i2a_map"] * 100, "s--", color=COLORS["stone"], lw=1.7, ms=4.5, label="OLS: Image → Audio (mAP)", zorder=3)

    ax.annotate(
        "A2I peak: k=128\n(2.96% mAP)",
        xy=(128, 2.96), xytext=(22, 3.45),
        fontsize=8.0, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=COLORS["peach"], edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=COLORS["deep_orange"], lw=1.2, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )
    ax.annotate(
        "I2A peak: k=384\n(3.30% mAP)",
        xy=(384, 3.30), xytext=(285, 3.65),
        fontsize=8.0, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=COLORS["pastel_blue"], edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=COLORS["deep_blue"], lw=1.2),
        zorder=6,
    )
    ax.annotate(
        "OLS collapses\nat k=512 (0.20–0.24%)",
        xy=(512, 0.24), xytext=(330, 0.65),
        fontsize=8.0, color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=COLORS["linen"], edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=COLORS["black"], lw=1.1),
        zorder=6,
    )

    ax.set_xticks([16, 64, 128, 192, 256, 384, 512])
    ax.set_xlim(0, 530)
    ax.set_ylim(0, 4.15)
    ax.set_xlabel("PCA Subspace Dimension $k$")
    ax.set_ylabel("mAP (%)")
    ax.set_title("A. PCA-k Subspace Sweep: OLS vs. Orthogonal Procrustes (mAP)", pad=10, loc="left")
    ax.legend(loc="lower left", frameon=True, fontsize=7.9)

    # --- Panel B: PCA-k Orthogonal Procrustes Recall@1 & Recall@5 ---
    ax = axes[0, 1]
    style_ax(ax, grid_axis="both")
    ax.axvspan(100, 210, color=COLORS["linen"], alpha=0.9, zorder=0)

    ax.plot(op["k"], op["a2i_r5"] * 100, "o-", color=COLORS["orange"], lw=2.2, ms=5.5, label="A2I Recall@5 (%)", zorder=4)
    ax.plot(op["k"], op["i2a_r5"] * 100, "s-", color=COLORS["blue"], lw=2.2, ms=5.5, label="I2A Recall@5 (%)", zorder=4)
    ax.plot(op["k"], op["a2i_r1"] * 100, "^--", color=COLORS["ochre"], lw=1.9, ms=5.0, label="A2I Recall@1 (%)", zorder=4)
    ax.plot(op["k"], op["i2a_r1"] * 100, "v--", color=COLORS["sage"], lw=1.9, ms=5.0, label="I2A Recall@1 (%)", zorder=4)

    # Annotate key points cleanly
    ax.text(128, 3.32 - 0.35, "3.32%", ha="center", va="top", fontsize=7.8, color=COLORS["black"], zorder=6)
    ax.text(192, 3.62 + 0.16, "3.62%", ha="center", va="bottom", fontsize=7.8, color=COLORS["black"], zorder=6)
    ax.text(384, 0.62 + 0.16, "I2A R@1: 0.62%", ha="center", va="bottom", fontsize=7.8, color=COLORS["black"], zorder=6)
    ax.text(128, 0.58 + 0.18, "A2I R@1: 0.58%", ha="center", va="bottom", fontsize=7.8, color=COLORS["black"], zorder=6)

    ax.set_xticks([16, 64, 128, 192, 256, 384, 512])
    ax.set_xlim(0, 530)
    ax.set_ylim(0, 4.45)
    ax.set_xlabel("PCA Subspace Dimension $k$")
    ax.set_ylabel("Recall (%)")
    ax.set_title("B. Orthogonal Procrustes Recall@1 & Recall@5 Across PCA-k", pad=10, loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), frameon=True, fontsize=8.0)

    # --- Panel C: Inductive Cal-1000 vs Transductive Oracle-4000 (5 seeds, PCA-128 & PCA-192) ---
    ax = axes[1, 0]
    style_ax(ax, grid_axis="y")

    # Compare OP PCA-128 (A2I) and OP PCA-192 (I2A) across R@1, R@5, mAP
    c128_ind = df_cal[(df_cal["solver"] == "Orthogonal Procrustes") & (df_cal["arch"] == "pca128_modality_kspace") & (df_cal["regime"] == "inductive_cal1000_test4000")].iloc[0]
    c128_ora = df_cal[(df_cal["solver"] == "Orthogonal Procrustes") & (df_cal["arch"] == "pca128_modality_kspace") & (df_cal["regime"] == "transductive_oracle_test4000")].iloc[0]
    c192_ind = df_cal[(df_cal["solver"] == "Orthogonal Procrustes") & (df_cal["arch"] == "pca192_modality_kspace") & (df_cal["regime"] == "inductive_cal1000_test4000")].iloc[0]
    c192_ora = df_cal[(df_cal["solver"] == "Orthogonal Procrustes") & (df_cal["arch"] == "pca192_modality_kspace") & (df_cal["regime"] == "transductive_oracle_test4000")].iloc[0]

    groups = [
        ("A2I R@1\n(PCA-128)", c128_ind["a2i_r1_mean"] * 100, c128_ind["a2i_r1_std"] * 100, c128_ora["a2i_r1_mean"] * 100, c128_ora["a2i_r1_std"] * 100),
        ("A2I R@5\n(PCA-128)", c128_ind["a2i_r5_mean"] * 100, c128_ind["a2i_r5_std"] * 100, c128_ora["a2i_r5_mean"] * 100, c128_ora["a2i_r5_std"] * 100),
        ("A2I mAP\n(PCA-128)", c128_ind["a2i_map_mean"] * 100, c128_ind["a2i_map_std"] * 100, c128_ora["a2i_map_mean"] * 100, c128_ora["a2i_map_std"] * 100),
        ("I2A R@1\n(PCA-192)", c192_ind["i2a_r1_mean"] * 100, c192_ind["i2a_r1_std"] * 100, c192_ora["i2a_r1_mean"] * 100, c192_ora["i2a_r1_std"] * 100),
        ("I2A R@5\n(PCA-192)", c192_ind["i2a_r5_mean"] * 100, c192_ind["i2a_r5_std"] * 100, c192_ora["i2a_r5_mean"] * 100, c192_ora["i2a_r5_std"] * 100),
        ("I2A mAP\n(PCA-192)", c192_ind["i2a_map_mean"] * 100, c192_ind["i2a_map_std"] * 100, c192_ora["i2a_map_mean"] * 100, c192_ora["i2a_map_std"] * 100),
    ]
    xg = np.arange(len(groups))
    wg = 0.34
    ax.axvline(2.5, color=COLORS["spine"], ls="--", lw=1.0, zorder=2)

    ind_m = [g[1] for g in groups]
    ind_s = [g[2] for g in groups]
    ora_m = [g[3] for g in groups]
    ora_s = [g[4] for g in groups]

    b_ind = ax.bar(
        xg - wg / 2, ind_m, width=wg, yerr=ind_s, capsize=3,
        color=COLORS["orange"], edgecolor="none", error_kw=dict(ecolor=COLORS["black"], lw=1.0),
        label="Inductive Cal-1000 (0 test leakage)", zorder=3,
    )
    b_ora = ax.bar(
        xg + wg / 2, ora_m, width=wg, yerr=ora_s, capsize=3,
        color=COLORS["sage"], edgecolor="none", error_kw=dict(ecolor=COLORS["black"], lw=1.0),
        label="Transductive Oracle-4000", zorder=3,
    )

    for bars, stds in ((b_ind, ind_s), (b_ora, ora_s)):
        for bar, sd in zip(bars, stds):
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, val + sd + 0.10,
                f"{val:.2f}", ha="center", va="bottom", fontsize=7.2, color=COLORS["black"], zorder=6,
            )

    ax.text(
        0.02, 0.96, "Inductive vs. Oracle gap < 0.06 pp across all metrics (5 seeds)",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.0, fontweight="bold", color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=COLORS["pastel_sage"], edgecolor="none"),
        zorder=6,
    )
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax.set_ylim(0, 6.55)
    ax.set_ylabel("Retrieval Score on 4,000 Test Gallery (%)")
    ax.set_title("C. Inductive Calibration Split vs. Transductive Oracle (5 Seeds)", pad=10, loc="left")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.88), frameon=True, fontsize=7.9)

    # --- Panel D: Unlabeled Calibration Size Sensitivity N_cal in [25, 1000] ---
    ax = axes[1, 1]
    style_ax(ax, grid_axis="both")
    ax.axvline(100, color=COLORS["deep_orange"], ls="--", lw=1.3, zorder=2)

    p128 = df_ncal[df_ncal["arch"] == "pca128_kspace"].groupby("n_cal").agg(
        a2i_map_m=("a2i_map", "mean"), a2i_map_s=("a2i_map", "std"),
        a2i_r5_m=("a2i_r5", "mean"), a2i_r5_s=("a2i_r5", "std"),
    ).reset_index()
    p192 = df_ncal[df_ncal["arch"] == "pca192_kspace"].groupby("n_cal").agg(
        i2a_map_m=("i2a_map", "mean"), i2a_map_s=("i2a_map", "std"),
        i2a_r5_m=("i2a_r5", "mean"), i2a_r5_s=("i2a_r5", "std"),
    ).reset_index()

    nc = p128["n_cal"].values
    series = [
        (p128["a2i_r5_m"] * 100, p128["a2i_r5_s"] * 100, COLORS["orange"], "o--", "A2I Recall@5 (PCA-128)"),
        (p192["i2a_r5_m"] * 100, p192["i2a_r5_s"] * 100, COLORS["blue"], "s--", "I2A Recall@5 (PCA-192)"),
        (p128["a2i_map_m"] * 100, p128["a2i_map_s"] * 100, COLORS["deep_orange"], "o-", "A2I mAP (PCA-128)"),
        (p192["i2a_map_m"] * 100, p192["i2a_map_s"] * 100, COLORS["sage"], "s-", "I2A mAP (PCA-192)"),
    ]
    for m, s, col, fmt, lbl in series:
        ax.plot(nc, m, fmt, color=col, lw=2.0, ms=5.2, label=lbl, zorder=4)
        ax.fill_between(nc, m - s, m + s, color=col, alpha=0.14, zorder=1)

    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 250, 500, 1000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(2.8, 5.15)
    ax.set_xlabel(r"Unlabeled Calibration Set Size $N_{\mathrm{cal}}$ (log scale)")
    ax.set_ylabel("Retrieval Score on 4,000 Test Gallery (%)")
    ax.set_title(r"D. Sensitivity to Unlabeled Calibration Size $N_{\mathrm{cal}}$ (5 Seeds)", pad=10, loc="left")

    ax.text(
        112, 3.00, r"Saturates by $N_{\mathrm{cal}} = 100$" + "\n(unpaired samples)",
        ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor=COLORS["peach"], edgecolor="none"),
        zorder=6,
    )
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.6, columnspacing=0.8)

    fig.suptitle(
        "Subspace Dimensionality Trade-Off & Zero-Leakage Inductive Cone-Offset Calibration",
        fontsize=12.8, fontweight="bold", color=COLORS["black"], y=0.955,
    )
    return save_fig(fig, "fig_exp4_pca_and_calibration", save_pdf=True, dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 7A (Appendix): Full-Dim Whitening & CORAL Alpha Sweep (1x3 Grid)
# ---------------------------------------------------------------------------
def generate_fig_app_whitening_coral() -> int:
    df = pd.read_csv(BIDIR_DIR / "ablation_moments_bidir.csv")

    base = df[df["centering"] == "modality_mean_zero"].iloc[0]
    w_mod = df[df["family"] == "4_whitening_modality"].sort_values("alpha")
    c_mod = df[df["family"] == "5_coral_modality"].sort_values("alpha")
    w_anc = df[df["family"] == "2_whitening_anchor"].sort_values("alpha")
    c_anc = df[df["family"] == "3_coral_anchor"].sort_values("alpha")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.45))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.17, wspace=0.22)

    metrics = [
        ("r1", "A. Recall@1 (%)", 1.15),
        ("r5", "B. Recall@5 (%)", 4.65),
        ("map", "C. mAP (%)", 4.10),
    ]
    alphas = w_mod["alpha"].values

    for ax, (mkey, title, ymax) in zip(axes, metrics):
        style_ax(ax, grid_axis="both")

        # Modality-Centered OP baseline ceilings (no 2nd-moment whitening)
        ax.axhline(base[f"a2i_{mkey}"] * 100, color=COLORS["orange"], ls=":", lw=1.6, zorder=2,
                   label="Baseline: Mod.-Cent. OP (A2I)")
        ax.axhline(base[f"i2a_{mkey}"] * 100, color=COLORS["blue"], ls=":", lw=1.6, zorder=2,
                   label="Baseline: Mod.-Cent. OP (I2A)")

        # Curves
        ax.plot(alphas, w_mod[f"a2i_{mkey}"] * 100, "o-", color=COLORS["orange"], lw=2.0, ms=5.5, mec="#FFFFFF", mew=0.6, label="Whitening (Mod., A2I)", zorder=5)
        ax.plot(alphas, w_mod[f"i2a_{mkey}"] * 100, "s--", color=COLORS["blue"], lw=2.0, ms=5.0, mec="#FFFFFF", mew=0.6, label="Whitening (Mod., I2A)", zorder=4)
        ax.plot(alphas, c_mod[f"a2i_{mkey}"] * 100, "^--", color=COLORS["ochre"], lw=1.8, ms=5, label="CORAL (Mod., A2I)", zorder=4)
        ax.plot(alphas, c_mod[f"i2a_{mkey}"] * 100, "v--", color=COLORS["sage"], lw=1.8, ms=5, label="CORAL (Mod., I2A)", zorder=4)
        ax.plot(alphas, w_anc[f"a2i_{mkey}"] * 100, "x-.", color=COLORS["stone"], lw=1.5, ms=5, label="Whitening (Anchor, A2I)", zorder=3)
        ax.plot(alphas, c_anc[f"i2a_{mkey}"] * 100, "d-.", color=COLORS["plum"], lw=1.5, ms=4.5, label="CORAL (Anchor, I2A)", zorder=3)

        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.05, 0.1, 0.2, 0.5])
        ax.set_xticklabels(["0.01", "0.05", "0.1", "0.2", "0.5"])
        ax.set_ylim(0, ymax)
        ax.set_xlabel(r"Covariance Shrinkage $\alpha$ (log scale)")
        ax.set_ylabel(title.split(". ")[1])
        ax.set_title(title, pad=8, loc="left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.975),
        ncol=4, frameon=True, fontsize=8.1, columnspacing=1.1,
    )
    return save_fig(fig, "fig_app_whitening_coral", save_pdf=True, dpi=300)


# ---------------------------------------------------------------------------
# FIGURE 7B (Appendix): Text Anchor Count Scaling N in [100, 10192] (1x3 Grid)
# ---------------------------------------------------------------------------
def generate_fig_app_anchor_scaling() -> int:
    df = pd.read_csv(BIDIR_DIR / "ablation_anchor_n_bidir.csv")

    # Use random-sampled rows for N < 10192 and fit_order for N = 10192
    df_sub = df[(df["sampling"] == "random") | (df["n_anchors"] == 10192)].copy()
    agg = df_sub.groupby(["variant", "n_anchors"]).agg(
        a2i_r1_m=("a2i_r1", "mean"), a2i_r1_s=("a2i_r1", "std"),
        a2i_r5_m=("a2i_r5", "mean"), a2i_r5_s=("a2i_r5", "std"),
        a2i_map_m=("a2i_map", "mean"), a2i_map_s=("a2i_map", "std"),
        i2a_r1_m=("i2a_r1", "mean"), i2a_r1_s=("i2a_r1", "std"),
        i2a_r5_m=("i2a_r5", "mean"), i2a_r5_s=("i2a_r5", "std"),
        i2a_map_m=("i2a_map", "mean"), i2a_map_s=("i2a_map", "std"),
    ).fillna(0.0).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.77, bottom=0.17, wspace=0.22)

    metrics = [
        ("r1", "A. Recall@1 (%)", 0.78),
        ("r5", "B. Recall@5 (%)", 4.30),
        ("map", "C. mAP (%)", 3.65),
    ]
    lines_spec = [
        ("pca128_modality", "a2i", COLORS["orange"], "o-", "PCA-128 Modality (A2I)"),
        ("pca128_modality", "i2a", COLORS["blue"], "s-", "PCA-128 Modality (I2A)"),
        ("centered_modality", "a2i", COLORS["ochre"], "^--", "Modality 512-d (A2I)"),
        ("centered_modality", "i2a", COLORS["sage"], "v--", "Modality 512-d (I2A)"),
        ("uncentered", "a2i", COLORS["stone"], "x:", "Uncentered 512-d (A2I)"),
        ("uncentered", "i2a", COLORS["plum"], "d:", "Uncentered 512-d (I2A)"),
    ]

    for ax, (mkey, title, ymax) in zip(axes, metrics):
        style_ax(ax, grid_axis="both")
        ax.axvspan(2000, 4000, color=COLORS["linen"], alpha=0.95, zorder=0)
        ax.axvline(2000, color=COLORS["spine"], ls="--", lw=1.0, zorder=2)
        ax.axvline(4000, color=COLORS["spine"], ls="--", lw=1.0, zorder=2)

        for var, prefix, col, fmt, lbl in lines_spec:
            sub = agg[agg["variant"] == var].sort_values("n_anchors")
            x = sub["n_anchors"].values
            m = sub[f"{prefix}_{mkey}_m"].values * 100.0
            s = sub[f"{prefix}_{mkey}_s"].values * 100.0
            ax.plot(x, m, fmt, color=col, lw=1.9, ms=4.8, label=lbl, zorder=4)
            if np.any(s > 0):
                ax.fill_between(x, m - s, m + s, color=col, alpha=0.12, zorder=1)

        ax.set_xscale("log")
        ax.set_xticks([100, 250, 500, 1000, 2000, 4000, 10192])
        ax.set_xticklabels(["100", "250", "500", "1k", "2k", "4k", "10.2k"], fontsize=8.0)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Number of Text Anchors $N$ (log scale)")
        ax.set_ylabel(title.split(". ")[1])
        ax.set_title(title, pad=8, loc="left")

        if mkey == "map":
            ax.text(
                2850, 0.35, "Saturation\n2k–4k",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COLORS["black"],
                bbox=dict(boxstyle="round,pad=0.22", facecolor=COLORS["peach"], edgecolor="none"),
                zorder=6,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.905),
        ncol=3, frameon=True, fontsize=8.2, columnspacing=1.4,
    )
    fig.suptitle(
        "Appendix: Text-Anchor Scaling (N = 100 to 10,192) Saturates Around N = 2,000–4,000 Captions",
        fontsize=12.0, fontweight="bold", color=COLORS["black"], y=0.965,
    )
    return save_fig(fig, "fig_app_anchor_scaling", save_pdf=True, dpi=300)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    apply_editorial_style()
    results = {}
    generators = [
        ("fig_pipeline", generate_fig_pipeline),
        ("fig_method_ols_vs_procrustes", generate_fig_method_ols_vs_procrustes),
        ("fig_exp1_modality_gap_geometry", generate_fig_exp1_modality_gap_geometry),
        ("fig_exp2_spectra_and_bounds", generate_fig_exp2_spectra_and_bounds),
        ("fig_exp3_main_benchmark_and_sota", generate_fig_exp3_main_benchmark_and_sota),
        ("fig_exp4_pca_and_calibration", generate_fig_exp4_pca_and_calibration),
        ("fig_app_whitening_coral", generate_fig_app_whitening_coral),
        ("fig_app_anchor_scaling", generate_fig_app_anchor_scaling),
    ]
    for name, fn in generators:
        results[name] = fn()

    print("\n=== SUMMARY ===")
    for name, ov in results.items():
        print(f"  {name}: {ov} overlaps")


if __name__ == "__main__":
    main()
