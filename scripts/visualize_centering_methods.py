from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "outputs" / "embeddings"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "orange": "#D97757",
    "deep_orange": "#B85334",
    "sage": "#6E9C82",
    "deep_sage": "#4A7A60",
    "blue": "#5B7FA6",
    "deep_blue": "#3D6085",
    "plum": "#8E7AB5",
    "deep_plum": "#6B5696",
    "ochre": "#D4A359",
    "stone": "#A8A29E",
    "linen": "#F7F5F0",
    "grid": "#EAE7E1",
    "spine": "#C8C4BC",
    "black": "#000000",
    "gray": "#5C5C5C",
}


def apply_editorial_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": COLORS["black"],
        "axes.labelsize": 8.8,
        "axes.labelcolor": COLORS["black"],
        "text.color": COLORS["black"],
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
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
        "legend.fontsize": 8.0,
        "legend.labelcolor": COLORS["black"],
    })


def l2_norm(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def fit_op(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(X.astype(np.float64).T @ Y.astype(np.float64), full_matrices=False)
    return (U @ Vt).astype(np.float32)


def eval_quick(pred: np.ndarray, tgt: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((pred - tgt) ** 2))
    P = l2_norm(pred)
    T = l2_norm(tgt)
    n = len(P)
    pos_cos = np.sum(P * T, axis=1)

    ranks = np.empty(n, dtype=np.int32)
    T_t = T.T
    for s in range(0, n, 512):
        e = min(s + 512, n)
        sims = P[s:e] @ T_t
        diag = sims[np.arange(e - s), np.arange(s, e)][:, None]
        ranks[s:e] = np.sum(sims > diag, axis=1) + 1

    rng = np.random.default_rng(42)
    idx_j = (np.arange(n) + rng.integers(1, n, size=n)) % n
    neg_cos = np.sum(P * T[idx_j], axis=1)

    return {
        "mse": mse,
        "mrr": float(np.mean(1.0 / ranks)) * 100.0,
        "r10": float(np.mean(ranks <= 10)) * 100.0,
        "pos_cos": pos_cos,
        "neg_cos": neg_cos,
        "pos_mean": float(np.mean(pos_cos)),
        "neg_mean": float(np.mean(neg_cos)),
        "gap_l2": float(np.linalg.norm(pred.mean(axis=0) - tgt.mean(axis=0))),
    }


def draw_cov_ellipse(
    ax: plt.Axes,
    pts: np.ndarray,
    color: str,
    zorder: float = 2.0,
    fill_alpha: float = 0.13,
    ls: str = "--",
    lw: float = 1.1,
) -> None:
    mean = pts.mean(axis=0)
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2.0 * 1.75 * np.sqrt(np.maximum(vals, 1e-8))
    ell = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor="none",
        alpha=fill_alpha,
        zorder=zorder,
    )
    ax.add_patch(ell)
    ell_border = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        alpha=0.72,
        lw=lw,
        ls=ls,
        zorder=zorder + 0.2,
    )
    ax.add_patch(ell_border)


def main() -> None:
    apply_editorial_style()

    a = np.load(EMB_DIR / "anchor_embeddings.npz")
    f = np.load(EMB_DIR / "flickr_embeddings.npz")
    X_text, Y_text = a["X_text"], a["Y_text"]
    X_audio, Y_image = f["X_audio"], f["Y_image"]

    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)

    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt
    Xa_c = X_audio - mu_Xa
    Yi_c = Y_image - mu_Yi

    W_unc = fit_op(X_text, Y_text)
    W_cen = fit_op(Xt_c, Yt_c)

    # 4 centering variants: (title, pred_audio, tgt_image, mapped_clap_text, clip_text)
    pred_1, tgt_1 = X_audio @ W_unc, Y_image
    tmap_1, ttgt_1 = X_text @ W_unc, Y_text

    pred_2, tgt_2 = (X_audio - mu_Xt) @ W_cen + mu_Yt, Y_image
    tmap_2, ttgt_2 = Xt_c @ W_cen + mu_Yt, Y_text

    pred_3, tgt_3 = Xa_c @ W_cen, Yi_c
    tmap_3, ttgt_3 = Xt_c @ W_cen, Yt_c

    pred_4, tgt_4 = Xa_c @ W_cen + mu_Yi, Y_image
    tmap_4, ttgt_4 = Xt_c @ W_cen + mu_Yt, Y_text  # original text anchor position as reference

    # PCA-128 reference for bar chart
    _, _, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx128, Vy128 = Vxt[:128].T.astype(np.float32), Vyt[:128].T.astype(np.float32)
    W128 = fit_op(Xt_c @ Vx128, Yt_c @ Vy128)
    m_pca128 = eval_quick(Xa_c @ Vx128 @ W128, Yi_c @ Vy128)

    methods = [
        ("1. Uncentered", pred_1, tgt_1, tmap_1, ttgt_1),
        ("2. Anchor Mean (Text)", pred_2, tgt_2, tmap_2, ttgt_2),
        ("3. Modality Mean (Zero) [Best]", pred_3, tgt_3, tmap_3, ttgt_3),
        ("4. Modality Mean (+Image)", pred_4, tgt_4, tmap_4, ttgt_4),
    ]
    stats = [eval_quick(p, t) for _, p, t, _, _ in methods]

    # Shared orthonormal 2D plane in CLIP 512-d space:
    # e1 = direction of CLIP image cone centroid mu_Yi
    # e2 = orthogonal component of CLIP text centroid mu_Yt (reveals true Text vs Image plane)
    e1 = mu_Yi.ravel().astype(np.float64)
    e1 = e1 / np.linalg.norm(e1)
    e2 = mu_Yt.ravel().astype(np.float64)
    e2 = e2 - np.dot(e2, e1) * e1
    e2 = e2 / np.linalg.norm(e2)
    basis = np.stack([e1, e2], axis=1).astype(np.float32)  # [512, 2]

    rng = np.random.default_rng(2026)
    sub_ai = rng.choice(len(X_audio), size=420, replace=False)
    sub_txt = rng.choice(len(X_text), size=420, replace=False)

    fig = plt.figure(figsize=(16.0, 9.8), dpi=300)
    gs = fig.add_gridspec(
        2, 4,
        height_ratios=[1.30, 0.90],
        hspace=0.44,
        wspace=0.22,
        left=0.095,
        right=0.98,
        top=0.855,
        bottom=0.075,
    )

    fig.suptitle(
        "Tác động của Text Anchors & 4 Cách Centering trong Không gian CLIP 512-d (5.000 cặp Flickr-SoundNet)",
        fontsize=13.5,
        fontweight="bold",
        color=COLORS["black"],
        y=0.965,
    )
    fig.text(
        0.5,
        0.927,
        r"Hàng trên: Chiếu thực tế lên mặt phẳng (trục Image $e_1 = \mu_{Y_i}/\|\mu_{Y_i}\|$, trục Text $e_2 \perp e_1$)   |   "
        "Hàng dưới: Hệ quả lên phân phối Cosine & hiệu năng Retrieval (MRR / R@10)",
        ha="center",
        va="center",
        fontsize=9.2,
        color=COLORS["gray"],
    )

    # -----------------------------------------------------------------------
    # ROW 1: 4 Geometric 2D Projection Panels (with Text Anchors included)
    # -----------------------------------------------------------------------
    for idx, ((title, pred, tgt, tmap, ttgt), st) in enumerate(zip(methods, stats)):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-0.82, 1.24)
        ax.set_ylim(-0.86, 1.26)
        ax.grid(True, color=COLORS["grid"], linewidth=0.65, zorder=0)

        ax.axhline(0, color=COLORS["spine"], lw=0.9, ls=":", zorder=1)
        ax.axvline(0, color=COLORS["spine"], lw=0.9, ls=":", zorder=1)
        ax.add_patch(Circle((0, 0), 0.72, fill=False, edgecolor="#DFDBD2", lw=0.85, ls="--", zorder=1))

        P2 = pred[sub_ai] @ basis
        T2 = tgt[sub_ai] @ basis
        TM2 = tmap[sub_txt] @ basis
        TT2 = ttgt[sub_txt] @ basis

        mu_p2 = pred.mean(axis=0) @ basis
        mu_t2 = tgt.mean(axis=0) @ basis
        mu_tm2 = tmap.mean(axis=0) @ basis
        mu_tt2 = ttgt.mean(axis=0) @ basis

        if idx == 2:
            ax.set_facecolor("#FCFBF8")
            for sp in ["left", "bottom", "top", "right"]:
                ax.spines[sp].set_visible(True)
                ax.spines[sp].set_color(COLORS["orange"])
                ax.spines[sp].set_linewidth(1.4)

        # 1) Text Anchor clouds (background bridge layer)
        txt_alpha = 0.22 if idx == 3 else 0.30
        draw_cov_ellipse(ax, TT2, COLORS["blue"], zorder=1.6, fill_alpha=0.10 if idx != 3 else 0.06, ls="-", lw=1.05)
        ax.scatter(TT2[:, 0], TT2[:, 1], s=8, color=COLORS["blue"], alpha=txt_alpha, edgecolors="none", zorder=2.0)
        if idx == 0:
            # Only in Panel 1 does Mapped CLAP Text differ in centroid from CLIP Text
            draw_cov_ellipse(ax, TM2, COLORS["plum"], zorder=1.8, fill_alpha=0.10, ls=":", lw=1.15)
            ax.scatter(TM2[:, 0], TM2[:, 1], s=8, color=COLORS["plum"], alpha=0.25, edgecolors="none", zorder=2.2)

        # 2) Image & Mapped Audio clouds
        draw_cov_ellipse(ax, T2, COLORS["sage"], zorder=2.4, fill_alpha=0.14, ls="--", lw=1.1)
        draw_cov_ellipse(ax, P2, COLORS["orange"], zorder=2.6, fill_alpha=0.14, ls="--", lw=1.1)
        ax.scatter(T2[:, 0], T2[:, 1], s=10, color=COLORS["sage"], alpha=0.38, edgecolors="none", zorder=3.0)
        ax.scatter(P2[:, 0], P2[:, 1], s=10, color=COLORS["orange"], alpha=0.38, edgecolors="none", zorder=3.2)

        # Panel-specific geometric cues & concise callouts
        if idx == 0:
            # Arrow from Mapped CLAP Text -> CLIP Text (unmatched norm)
            ax.add_patch(FancyArrowPatch(
                (mu_tm2[0], mu_tm2[1]), (mu_tt2[0], mu_tt2[1]),
                arrowstyle="->,head_width=2.8,head_length=4.0", color=COLORS["deep_plum"], lw=1.2, ls="--", zorder=5.5,
            ))
            # Arrow between Mapped Audio & Image
            ax.add_patch(FancyArrowPatch(
                (mu_p2[0], mu_p2[1]), (mu_t2[0], mu_t2[1]),
                arrowstyle="<->,head_width=3.0,head_length=4.2", color=COLORS["black"], lw=1.35, zorder=6.0,
            ))
            ax.text(
                0.22, -0.64,
                "W_unc cố xoay tâm Text\n→ Kéo Audio lệch khỏi Image",
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=COLORS["black"], zorder=7.5,
                bbox=dict(boxstyle="round,pad=0.24", facecolor=COLORS["linen"], edgecolor=COLORS["spine"], lw=0.8),
            )
        elif idx == 1:
            # Arrow between Mapped Audio (pulled to Text!) and Image
            ax.add_patch(FancyArrowPatch(
                (mu_p2[0], mu_p2[1]), (mu_t2[0], mu_t2[1]),
                arrowstyle="<->,head_width=3.0,head_length=4.2", color=COLORS["black"], lw=1.35, zorder=6.0,
            ))
            ax.text(
                0.56, 0.44,
                f"Gap={st['gap_l2']:.2f}",
                ha="left", va="center", fontsize=7.6, fontweight="bold", color=COLORS["black"], zorder=7.5,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor=COLORS["spine"], lw=0.75),
            )
            ax.text(
                0.22, -0.64,
                "Recenter bằng tâm Text:\nAudio bị kéo về cụm Text, lệch Image",
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=COLORS["deep_blue"], zorder=7.5,
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#EEF4FA", edgecolor=COLORS["blue"], lw=0.8),
            )
        elif idx == 2:
            for ang in [25, 135, 225, 315]:
                rad = np.radians(ang)
                ax.plot([0, 0.56 * np.cos(rad)], [0, 0.56 * np.sin(rad)], color=COLORS["gray"], lw=0.85, alpha=0.55, zorder=3.5)
            ax.text(
                0.22, -0.64,
                "Text, Audio, Image cùng về O\n→ Góc mở 360°, Cosine thuần ngữ nghĩa",
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=COLORS["deep_orange"], zorder=7.5,
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF4EE", edgecolor=COLORS["orange"], lw=0.85),
            )
        else:
            ax.plot([0, 1.12], [0, 0.46], color=COLORS["deep_blue"], lw=1.1, ls="--", alpha=0.8, zorder=4.0)
            ax.plot([0, 1.12], [0, -0.46], color=COLORS["deep_blue"], lw=1.1, ls="--", alpha=0.8, zorder=4.0)
            ax.fill([0, 1.12, 1.12], [0, 0.46, -0.46], color=COLORS["blue"], alpha=0.07, zorder=1.2)
            ax.text(
                0.22, -0.64,
                "Bỏ tâm Text, cộng lại tâm Image\n→ Chồng nhau nhưng bị nén nón (Hubness)",
                ha="center", va="center", fontsize=7.4, fontweight="bold", color=COLORS["deep_blue"], zorder=7.5,
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#EEF4FA", edgecolor=COLORS["blue"], lw=0.8),
            )

        # Centroid markers
        ax.scatter([mu_tt2[0]], [mu_tt2[1]], s=65, marker="s", color=COLORS["deep_blue"], edgecolor="#FFFFFF", lw=0.9, zorder=6.2)
        if idx == 0:
            ax.scatter([mu_tm2[0]], [mu_tm2[1]], s=72, marker="^", color=COLORS["deep_plum"], edgecolor="#FFFFFF", lw=0.9, zorder=6.3)
        ax.scatter([mu_t2[0]], [mu_t2[1]], s=82, marker="D", color=COLORS["deep_sage"], edgecolor="#FFFFFF", lw=0.95, zorder=6.5)
        ax.scatter([mu_p2[0]], [mu_p2[1]], s=98, marker="*", color=COLORS["deep_orange"], edgecolor="#FFFFFF", lw=0.75, zorder=6.8)

        # Origin O
        ax.scatter([0], [0], s=42, marker="+", color=COLORS["black"], lw=1.6, zorder=7.0)
        if idx in (0, 1, 3):
            ax.text(-0.08, -0.08, "O", fontsize=8.3, fontweight="bold", color=COLORS["black"], ha="right", va="top", zorder=7.0)

        ax.set_title(f"{title}\nMRR: {st['mrr']:.2f}%  |  MSE: {st['mse']:.4f}", pad=7, fontsize=9.6)
        ax.set_xlabel(r"Trục hình nón Image ($e_1$)", fontsize=8.1)
        if idx == 0:
            ax.set_ylabel(r"Trục hình nón Text ($e_2 \perp e_1$)", fontsize=8.3)
        else:
            ax.set_yticklabels([])

    # Shared legend for Row 1 placed cleanly between Row 1 and Row 2
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=COLORS["deep_blue"], markersize=6.8, label="CLIP Text Anchors (Tâm)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=COLORS["deep_plum"], markersize=7.5, label="CLAP Text ánh xạ (Cách 1)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=COLORS["deep_sage"], markersize=6.5, label="CLIP Image Gallery (Tâm)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=COLORS["deep_orange"], markersize=9.5, label="CLAP Audio ánh xạ (Tâm)"),
        plt.Line2D([0], [0], marker="+", color=COLORS["black"], linestyle="None", markersize=7, markeredgewidth=1.5, label="Gốc O(0,0)"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.51, 0.435),
        ncol=5,
        frameon=True,
        facecolor=COLORS["linen"],
        edgecolor=COLORS["spine"],
        fontsize=8.0,
        columnspacing=1.1,
        handletextpad=0.45,
    )

    # -----------------------------------------------------------------------
    # ROW 2 LEFT (cols 0-1): Matched vs Unmatched Cosine Distributions
    # -----------------------------------------------------------------------
    ax_cos = fig.add_subplot(gs[1, 0:2])
    ax_cos.grid(True, axis="x", color=COLORS["grid"], lw=0.7, zorder=0)
    ax_cos.axvline(0.0, color=COLORS["spine"], lw=1.0, ls=":", zorder=1)

    y_positions = [3, 2, 1, 0]
    short_labels = [
        "1. Uncentered",
        "2. Anchor Mean\n(Text)",
        "3. Modality Mean\n(Zero) [Best]",
        "4. Modality Mean\n(+Image)",
    ]
    for row_i, (st, ypos) in enumerate(zip(stats, y_positions)):
        neg_m, neg_s = float(np.mean(st["neg_cos"])), float(np.std(st["neg_cos"]))
        pos_m, pos_s = float(np.mean(st["pos_cos"])), float(np.std(st["pos_cos"]))
        delta = pos_m - neg_m
        snr = delta / max(neg_s, 1e-6)

        ax_cos.plot(
            [neg_m - neg_s, neg_m + neg_s], [ypos - 0.14, ypos - 0.14],
            color=COLORS["stone"], lw=4.5, solid_capstyle="round", alpha=0.85, zorder=3,
            label="Cặp sai (mean ± 1σ)" if row_i == 0 else None,
        )
        ax_cos.scatter([neg_m], [ypos - 0.14], s=32, color=COLORS["gray"], zorder=4)

        sig_col = COLORS["orange"] if row_i == 2 else COLORS["blue"]
        ax_cos.plot(
            [pos_m - pos_s, pos_m + pos_s], [ypos + 0.14, ypos + 0.14],
            color=sig_col, lw=4.5, solid_capstyle="round", alpha=0.92, zorder=3.5,
            label="Cặp đúng (mean ± 1σ)" if row_i == 0 else None,
        )
        ax_cos.scatter([pos_m], [ypos + 0.14], s=38, color=COLORS["deep_orange"] if row_i == 2 else COLORS["deep_blue"], zorder=4.5)

        text_x = max(pos_m + pos_s, neg_m + neg_s) + 0.025
        ax_cos.text(
            text_x, ypos,
            f"Δ={delta:+.3f} (SNR={snr:.2f}σ)",
            va="center", ha="left", fontsize=8.0,
            fontweight="bold" if row_i == 2 else "normal",
            color=COLORS["deep_orange"] if row_i == 2 else COLORS["black"],
            zorder=6,
        )

    ax_cos.set_yticks(y_positions)
    ax_cos.set_yticklabels(short_labels, fontweight="bold")
    ax_cos.set_xlim(-0.18, 1.04)
    ax_cos.set_ylim(-0.6, 3.65)
    ax_cos.set_xlabel("Cosine Similarity (Cặp đúng vs. Cặp sai ngẫu nhiên)")
    ax_cos.set_title("Tách biệt Tín hiệu / Nhiễu trong Cosine Similarity", pad=8)
    ax_cos.legend(loc="upper right", fontsize=7.9)

    # -----------------------------------------------------------------------
    # ROW 2 RIGHT (cols 2-3): Quantitative Retrieval Bar Chart (MRR & R@10)
    # -----------------------------------------------------------------------
    ax_bar = fig.add_subplot(gs[1, 2:4])
    ax_bar.grid(True, axis="y", color=COLORS["grid"], lw=0.7, zorder=0)

    bar_labels = [
        "1. Uncentered",
        "2. Anchor\nMean",
        "3. Modality\n(Zero) [Best]",
        "4. Modality\n(+Image)",
        "3+ PCA-128\n(Mod. Zero)",
    ]
    mrr_vals = [s["mrr"] for s in stats] + [m_pca128["mrr"]]
    r10_vals = [s["r10"] for s in stats] + [m_pca128["r10"]]

    x = np.arange(len(bar_labels))
    w = 0.36
    mrr_colors = [COLORS["stone"], COLORS["blue"], COLORS["orange"], COLORS["plum"], COLORS["deep_orange"]]
    r10_colors = ["#D0CCC6", "#A8C0D8", "#F0B098", "#C8BCDD", "#E29578"]

    bars_mrr = ax_bar.bar(x - w / 2, mrr_vals, width=w, color=mrr_colors, edgecolor="#FFFFFF", lw=0.8, zorder=3, label="MRR (%)")
    bars_r10 = ax_bar.bar(x + w / 2, r10_vals, width=w, color=r10_colors, edgecolor="#FFFFFF", lw=0.8, zorder=3, label="Recall@10 (%)")

    for bar, val in zip(bars_mrr, mrr_vals):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COLORS["black"], zorder=6)
    for bar, val in zip(bars_r10, r10_vals):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.6, color=COLORS["gray"], zorder=6)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(bar_labels, fontsize=8.0)
    ax_bar.set_ylim(0, 7.9)
    ax_bar.set_ylabel("Hiệu năng truy xuất A→I (%)")
    ax_bar.set_title("Hiệu năng Audio → Image Retrieval trên 5.000 cặp Flickr", pad=8)
    ax_bar.legend(loc="upper left", fontsize=8.0)

    out_png = OUT_DIR / "centering_comparison_visual.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
