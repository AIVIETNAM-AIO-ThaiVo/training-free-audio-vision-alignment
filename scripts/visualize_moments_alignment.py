import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D

# Typography & clean publication style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
})

COLORS = {
    "source": "#2563EB",      # Blue: Modality A (CLAP / Audio)
    "target": "#EA580C",      # Orange: Modality B (CLIP / Image)
    "pair": "#64748B",        # Slate: matching pair connector
    "p1": "#94A3B8",          # Muted slate for Raw
    "p2": "#2563EB",          # Blue for 1st moment
    "p3": "#059669",          # Emerald for 2nd moment
    "pos": "#059669",
    "neg": "#DC2626",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "subtext": "#475569",
}


def l2_normalize(X, eps=1e-12):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def shrinkage_cov(X, alpha=0.10):
    """Regularized covariance: (1 - alpha)*Sigma + alpha*(tr(Sigma)/d)*I."""
    d = X.shape[1]
    cov = np.cov(X, rowvar=False)
    trace_scale = np.trace(cov) / d
    return (1.0 - alpha) * cov + alpha * trace_scale * np.eye(d)


def matrix_power_sym(M, power):
    eigvals, eigvecs = np.linalg.eigh(M)
    eigvals = np.maximum(eigvals, 1e-8)
    return (eigvecs * (eigvals ** power)) @ eigvecs.T


def orthogonal_procrustes(X, Y):
    """Find orthogonal W minimizing ||X W - Y||_F."""
    U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
    return U @ Vt


def coral_align(X_s, X_t, alpha=0.05):
    """Center both, whiten X_s, recolor to X_t covariance."""
    Xs_c = X_s - X_s.mean(axis=0, keepdims=True)
    Xt_c = X_t - X_t.mean(axis=0, keepdims=True)
    Cs = shrinkage_cov(Xs_c, alpha=alpha)
    Ct = shrinkage_cov(Xt_c, alpha=alpha)
    Xs_white = Xs_c @ matrix_power_sym(Cs, -0.5)
    Xs_coral = Xs_white @ matrix_power_sym(Ct, 0.5)
    return Xs_coral, Xt_c


def draw_cov_ellipse(ax, mean, cov, n_std=1.8, edgecolor="black", facecolor="none",
                     lw=1.8, ls="-", alpha=0.9, zorder=2):
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(np.maximum(eigvals, 1e-8))
    ell = Ellipse(
        xy=mean, width=width, height=height, angle=angle,
        edgecolor=edgecolor, facecolor=facecolor,
        linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(ell)
    return ell


def generate_2d_demo(seed=42, n=160):
    """Generate 2D paired embeddings with clear offset gap + anisotropy mismatch."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))

    # Modality A (CLAP-like): shifted + strongly anisotropic (elongated tilted ellipse)
    theta_a = np.deg2rad(28)
    Ra = np.array([[np.cos(theta_a), -np.sin(theta_a)],
                   [np.sin(theta_a),  np.cos(theta_a)]])
    Sa = np.diag([1.65, 0.28])
    mu_a = np.array([-1.75, 1.35])
    X_a = Z @ Sa @ Ra.T + mu_a + rng.normal(scale=0.06, size=(n, 2))

    # Modality B (CLIP-like): different offset + differently stretched
    theta_b = np.deg2rad(-35)
    Rb = np.array([[np.cos(theta_b), -np.sin(theta_b)],
                   [np.sin(theta_b),  np.cos(theta_b)]])
    Sb = np.diag([0.75, 1.15])
    mu_b = np.array([1.55, -1.15])
    X_b = Z @ Sb @ Rb.T + mu_b + rng.normal(scale=0.06, size=(n, 2))

    angles = np.arctan2(Z[:, 1], Z[:, 0])
    idx = np.argsort(angles)[::max(1, n // 14)][:14]
    return X_a, X_b, idx


def generate_hd_benchmark(seed=7, n_train=600, n_test=400, d=64):
    """High-dimensional simulation (d=64) mirroring CLIP/CLAP cross-modal gap & anisotropy.
    Fit Procrustes on Anchor Texts (X_txt, Y_txt), evaluate on Test Audio/Image (X_aud, Y_img)
    which exhibit both a modality offset shift and mismatched covariance anisotropy.
    """
    rng = np.random.default_rng(seed)
    Z_tr = rng.normal(size=(n_train, d))
    Z_te = rng.normal(size=(n_test, d))

    Qa, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Qb, _ = np.linalg.qr(rng.normal(size=(d, d)))

    # Modality A (Audio/CLAP): strongly anisotropic (few dominant axes)
    idx = np.arange(1, d + 1, dtype=float)
    scales_a_txt = 2.8 * (idx ** -0.95)
    scales_a_aud = 3.2 * (idx ** -1.05)
    # Modality B (Image/CLIP): milder decay (more isotropic)
    scales_b_txt = 1.2 * (idx ** -0.20)
    scales_b_img = 1.25 * (idx ** -0.22)

    def unit_vec():
        v = rng.normal(size=(1, d))
        return v / np.linalg.norm(v)

    mu_a_txt = unit_vec() * 2.2
    mu_a_aud = mu_a_txt + unit_vec() * 3.8
    mu_b_txt = unit_vec() * 2.2
    mu_b_img = mu_b_txt + unit_vec() * 3.5

    Xa_tr = (Z_tr * scales_a_txt) @ Qa.T + mu_a_txt + rng.normal(scale=0.07, size=(n_train, d))
    Xb_tr = (Z_tr * scales_b_txt) @ Qb.T + mu_b_txt + rng.normal(scale=0.07, size=(n_train, d))

    Xa_te = (Z_te * scales_a_aud) @ Qa.T + mu_a_aud + rng.normal(scale=0.08, size=(n_test, d))
    Xb_te = (Z_te * scales_b_img) @ Qb.T + mu_b_img + rng.normal(scale=0.08, size=(n_test, d))

    results = {}

    # P1: Raw (L2-norm + Procrustes, no centering)
    Xa_tr_p1, Xb_tr_p1 = l2_normalize(Xa_tr), l2_normalize(Xb_tr)
    Xa_te_p1, Xb_te_p1 = l2_normalize(Xa_te), l2_normalize(Xb_te)
    W1 = orthogonal_procrustes(Xa_tr_p1, Xb_tr_p1)
    pred1 = l2_normalize(Xa_te_p1 @ W1)
    results["P1"] = evaluate_hd(pred1, Xb_te_p1, Xa_te_p1)

    # P2: 1st Moment (Per-modality Centering + L2-norm + Procrustes)
    Xa_tr_p2 = l2_normalize(Xa_tr - Xa_tr.mean(axis=0, keepdims=True))
    Xb_tr_p2 = l2_normalize(Xb_tr - Xb_tr.mean(axis=0, keepdims=True))
    Xa_te_p2 = l2_normalize(Xa_te - Xa_te.mean(axis=0, keepdims=True))
    Xb_te_p2 = l2_normalize(Xb_te - Xb_te.mean(axis=0, keepdims=True))
    W2 = orthogonal_procrustes(Xa_tr_p2, Xb_tr_p2)
    pred2 = l2_normalize(Xa_te_p2 @ W2)
    results["P2"] = evaluate_hd(pred2, Xb_te_p2, Xa_te_p2)

    # P3: 2nd Moment (Per-modality Centering + Shrinkage Whitening + L2-norm + Procrustes)
    alpha = 0.12
    def whiten_norm(X):
        Xc = X - X.mean(axis=0, keepdims=True)
        C = shrinkage_cov(Xc, alpha=alpha)
        return l2_normalize(Xc @ matrix_power_sym(C, -0.5))

    Xa_tr_p3, Xb_tr_p3 = whiten_norm(Xa_tr), whiten_norm(Xb_tr)
    Xa_te_p3, Xb_te_p3 = whiten_norm(Xa_te), whiten_norm(Xb_te)
    W3 = orthogonal_procrustes(Xa_tr_p3, Xb_tr_p3)
    pred3 = l2_normalize(Xa_te_p3 @ W3)
    results["P3"] = evaluate_hd(pred3, Xb_te_p3, Xa_te_p3)

    return results


def evaluate_hd(pred, target, source_pre):
    sim = pred @ target.T
    n = sim.shape[0]
    ranks = np.argsort(-sim, axis=1)
    r1 = np.mean(ranks[:, 0] == np.arange(n)) * 100.0
    r5 = np.mean([i in ranks[i, :5] for i in range(n)]) * 100.0

    pos_sim = np.diag(sim)
    mask = ~np.eye(n, dtype=bool)
    neg_sim = sim[mask]

    G_s = source_pre @ source_pre.T
    G_t = target @ target.T
    delta = float(np.sqrt(np.mean((G_s - G_t) ** 2)))

    cov = np.cov(source_pre, rowvar=False)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eigvals_norm = eigvals / np.sum(eigvals)

    return {
        "r1": r1,
        "r5": r5,
        "delta": delta,
        "pos_sim": pos_sim,
        "neg_sim": neg_sim,
        "eig_norm": eigvals_norm,
    }


def main():
    out_dir = os.path.join("project-1-audio-image-alignment", "figures")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "moments_alignment_comparison.png")

    # Row 1 (2D geometry)
    Xa_raw, Xb_raw, pair_idx = generate_2d_demo()

    Xa_c = Xa_raw - Xa_raw.mean(axis=0, keepdims=True)
    Xb_c = Xb_raw - Xb_raw.mean(axis=0, keepdims=True)
    W_c = orthogonal_procrustes(Xa_c, Xb_c)
    Xa_p2 = Xa_c @ W_c

    Xa_coral_pre, Xb_p3 = coral_align(Xa_raw, Xb_raw, alpha=0.05)
    W_p3 = orthogonal_procrustes(Xa_coral_pre, Xb_p3)
    Xa_p3 = Xa_coral_pre @ W_p3

    # Row 2 (64D quantitative)
    hd = generate_hd_benchmark()

    fig = plt.figure(figsize=(16.5, 9.8), dpi=300)
    gs = fig.add_gridspec(
        2, 3,
        left=0.055, right=0.955, top=0.840, bottom=0.088,
        wspace=0.28, hspace=0.40
    )

    fig.suptitle(
        "So sánh Tiền xử lý Embedding: Không Center (P1)  vs.  Mô-men bậc 1 (P2)  vs.  Mô-men bậc 2 / CORAL (P3)",
        fontsize=14.2, fontweight="bold", color=COLORS["text"], y=0.968
    )
    fig.text(
        0.5, 0.925,
        "Hàng 1: Trực giác hình học 2D (vị trí tâm μ và hình dạng hiệp phương sai Σ)   |   "
        "Hàng 2: Hiệu quả định lượng trên không gian 64D mô phỏng Modality Gap & Anisotropy",
        ha="center", va="center", fontsize=10.0, color=COLORS["subtext"]
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Modality A (VD: CLAP Audio)",
               markerfacecolor=COLORS["source"], markersize=7.5),
        Line2D([0], [0], marker="s", color="w", label="Modality B (VD: CLIP Image)",
               markerfacecolor=COLORS["target"], markersize=7.2),
        Line2D([0], [0], color=COLORS["pair"], lw=1.3, ls="--", label="Cặp tương ứng (Matching pairs)"),
        Line2D([0], [0], color=COLORS["source"], lw=2.0, label="Elip hiệp phương sai 1.8σ"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.895),
        ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.4
    )

    row1_configs = [
        (
            0, Xa_raw, Xb_raw,
            "1A. Không Center (Raw / P1)",
            "Lệch cả tâm (μA ≠ μB) lẫn hình dạng (ΣA ≠ ΣB)",
            (-5.0, 5.0), (-4.5, 4.5), True
        ),
        (
            1, Xa_p2, Xb_c,
            "1B. Centering — Mô-men bậc 1 (P2)",
            "Trùng tâm tại (0, 0), nhưng độ dẹt Σ vẫn lệch nhau",
            (-4.2, 4.2), (-4.2, 4.2), False
        ),
        (
            2, Xa_p3, Xb_p3,
            "1C. Whitening / CORAL — Mô-men bậc 2 (P3)",
            "Khớp cả tâm μ lẫn hiệp phương sai Σ → cặp trùng khít",
            (-4.2, 4.2), (-4.2, 4.2), False
        ),
    ]

    for col, Xa_plot, Xb_plot, title, subtitle, xlim, ylim, show_means in row1_configs:
        ax = fig.add_subplot(gs[0, col])
        ax.grid(True, color=COLORS["grid"], linewidth=0.7, zorder=0)
        ax.axhline(0, color="#94A3B8", lw=1.0, ls=":", zorder=2)
        ax.axvline(0, color="#94A3B8", lw=1.0, ls=":", zorder=2)

        draw_cov_ellipse(ax, Xa_plot.mean(0), np.cov(Xa_plot, rowvar=False), n_std=1.8,
                         edgecolor=COLORS["source"], facecolor="#DBEAFE", lw=2.0, alpha=0.35, zorder=1)
        draw_cov_ellipse(ax, Xa_plot.mean(0), np.cov(Xa_plot, rowvar=False), n_std=1.8,
                         edgecolor=COLORS["source"], facecolor="none", lw=2.0, alpha=0.95, zorder=4)
        draw_cov_ellipse(ax, Xb_plot.mean(0), np.cov(Xb_plot, rowvar=False), n_std=1.8,
                         edgecolor=COLORS["target"], facecolor="#FFEDD5", lw=2.0, alpha=0.35, zorder=1)
        draw_cov_ellipse(ax, Xb_plot.mean(0), np.cov(Xb_plot, rowvar=False), n_std=1.8,
                         edgecolor=COLORS["target"], facecolor="none", lw=2.0, alpha=0.95, zorder=4)

        for i in pair_idx:
            ax.plot([Xa_plot[i, 0], Xb_plot[i, 0]], [Xa_plot[i, 1], Xb_plot[i, 1]],
                    color=COLORS["pair"], lw=1.0, ls="--", alpha=0.65, zorder=2.5)

        ax.scatter(Xa_plot[:, 0], Xa_plot[:, 1], s=18, color=COLORS["source"],
                   alpha=0.75, edgecolors="white", linewidths=0.3, zorder=3)
        ax.scatter(Xb_plot[:, 0], Xb_plot[:, 1], s=18, marker="s", color=COLORS["target"],
                   alpha=0.75, edgecolors="white", linewidths=0.3, zorder=3)

        ma, mb = Xa_plot.mean(0), Xb_plot.mean(0)
        if show_means:
            ax.scatter(*ma, s=90, marker="X", color="#1E3A8A", edgecolors="white", lw=1.0, zorder=6)
            ax.scatter(*mb, s=90, marker="X", color="#9A3412", edgecolors="white", lw=1.0, zorder=6)
            ax.annotate("μA", xy=ma, xytext=(ma[0] - 1.1, ma[1] + 1.05),
                        fontsize=9.5, fontweight="bold", color="#1E3A8A",
                        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.1), zorder=7)
            ax.annotate("μB", xy=mb, xytext=(mb[0] + 0.9, mb[1] - 1.15),
                        fontsize=9.5, fontweight="bold", color="#9A3412",
                        arrowprops=dict(arrowstyle="->", color="#9A3412", lw=1.1), zorder=7)
        else:
            ax.scatter(0, 0, s=75, marker="X", color=COLORS["text"], edgecolors="white", lw=1.0, zorder=6)

        mean_dist = np.mean(np.linalg.norm(Xa_plot - Xb_plot, axis=1))
        ax.text(
            0.03, 0.95, f"Khoảng cách TB cặp: {mean_dist:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.8,
            fontweight="bold", color=COLORS["text"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
            zorder=7
        )

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, pad=18, color=COLORS["text"])
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.5, color=COLORS["subtext"])
        ax.set_xlabel("Trục 1")
        ax.set_ylabel("Trục 2" if col == 0 else "")

    # ==================== ROW 2: 64D QUANTITATIVE ====================
    ax2a = fig.add_subplot(gs[1, 0])
    ax2a.grid(True, color=COLORS["grid"], linewidth=0.7, zorder=0)
    k_show = 20
    dims = np.arange(1, k_show + 1)
    ax2a.plot(dims, hd["P1"]["eig_norm"][:k_show] * 100, "o--", color=COLORS["p1"],
              lw=2.0, ms=4.5, label="P1: Không Center", zorder=3)
    ax2a.plot(dims, hd["P2"]["eig_norm"][:k_show] * 100, "s-", color=COLORS["p2"],
              lw=2.0, ms=4.5, label="P2: Centering (Bậc 1)", zorder=3.5)
    ax2a.plot(dims, hd["P3"]["eig_norm"][:k_show] * 100, "^-", color=COLORS["p3"],
              lw=2.2, ms=5.0, label="P3: Whitening/CORAL (Bậc 2)", zorder=4)
    ax2a.axhline(100.0 / 64.0, color="#64748B", lw=1.2, ls=":", zorder=2,
                 label="Đẳng hướng lý tưởng (1/D)")

    ax2a.set_title("2A. Phổ Phương sai theo Chiều (Anisotropy)", pad=10)
    ax2a.set_xlabel("Thứ hạng thành phần chính (Top-20 / 64)")
    ax2a.set_ylabel("Tỉ lệ phương sai (%)")
    ax2a.set_xticks([1, 5, 10, 15, 20])
    ax2a.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax2b = fig.add_subplot(gs[1, 1])
    ax2b.grid(True, axis="y", color=COLORS["grid"], linewidth=0.7, zorder=0)
    methods = ["P1\n(Raw)", "P2\n(Bậc 1)", "P3\n(Bậc 2)"]
    keys = ["P1", "P2", "P3"]
    pos_means = [np.mean(hd[k]["pos_sim"]) for k in keys]
    pos_stds = [np.std(hd[k]["pos_sim"]) for k in keys]
    neg_means = [np.mean(hd[k]["neg_sim"]) for k in keys]
    neg_stds = [np.std(hd[k]["neg_sim"]) for k in keys]

    x = np.arange(len(methods))
    w = 0.34
    ax2b.bar(x - w / 2, pos_means, width=w, yerr=pos_stds, capsize=4,
             color=COLORS["pos"], alpha=0.88, edgecolor="white", label="Cặp đúng (Positive)", zorder=3)
    ax2b.bar(x + w / 2, neg_means, width=w, yerr=neg_stds, capsize=4,
             color=COLORS["neg"], alpha=0.78, edgecolor="white", label="Cặp sai (Negative)", zorder=3)

    for i, (pm, nm) in enumerate(zip(pos_means, neg_means)):
        gap = pm - nm
        ax2b.text(x[i] - w / 2, pm + pos_stds[i] + 0.03, f"{pm:.2f}",
                  ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46", zorder=6)
        ax2b.text(x[i] + w / 2, nm + neg_stds[i] + 0.03, f"{nm:.2f}",
                  ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#991B1B", zorder=6)
        ax2b.text(x[i], -0.15, f"Δ = {gap:.2f}", ha="center", va="top",
                  fontsize=8.6, fontweight="bold", color=COLORS["text"], zorder=6)

    ax2b.axhline(0, color="#94A3B8", lw=1.0, zorder=2)
    ax2b.set_ylim(-0.28, 1.18)
    ax2b.set_xticks(x)
    ax2b.set_xticklabels(methods)
    ax2b.set_ylabel("Cosine Similarity (TB ± SD)")
    ax2b.set_title("2B. Độ tách bạch Cosine (Positive vs. Negative)", pad=10)
    ax2b.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax2c = fig.add_subplot(gs[1, 2])
    ax2c.grid(True, axis="y", color=COLORS["grid"], linewidth=0.7, zorder=0)

    r1_vals = [hd[k]["r1"] for k in keys]
    delta_vals = [hd[k]["delta"] for k in keys]
    bar_colors = [COLORS["p1"], COLORS["p2"], COLORS["p3"]]

    bars = ax2c.bar(x, r1_vals, width=0.52, color=bar_colors, edgecolor="white", alpha=0.90, zorder=3)
    for bar, val in zip(bars, r1_vals):
        ax2c.text(bar.get_x() + bar.get_width() / 2, val + 2.2, f"{val:.1f}%",
                  ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=COLORS["text"], zorder=6)

    ax2c.set_ylim(0, 118)
    ax2c.set_xticks(x)
    ax2c.set_xticklabels(methods)
    ax2c.set_ylabel("Retrieval Recall@1 (%) ↑", color=COLORS["text"])
    ax2c.set_title("2C. Recall@1 (Cột) & Gram Discrepancy δ (Đường)", pad=10)

    ax2c_r = ax2c.twinx()
    ax2c_r.spines["top"].set_visible(False)
    ax2c_r.plot(x, delta_vals, "D-", color="#7C3AED", lw=2.2, ms=6.5, label="Gram δ ↓", zorder=5)
    for xi, dv in zip(x, delta_vals):
        offset_y = max(delta_vals) * 0.06
        ax2c_r.text(xi, dv + offset_y, f"δ={dv:.3f}", ha="center", va="bottom",
                    fontsize=8.4, fontweight="bold", color="#6D28D9",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#DDD6FE", alpha=0.92),
                    zorder=7)
    ax2c_r.set_ylim(0, max(delta_vals) * 1.42)
    ax2c_r.set_ylabel("Gram Discrepancy δ ↓ (Maystre et al.)", color="#6D28D9")
    ax2c_r.tick_params(axis="y", colors="#6D28D9")

    fig.text(
        0.5, 0.022,
        "Tóm tắt:  P1 (Raw) bị khóa bởi Offset Gap  →  P2 (Mô-men bậc 1) xóa Offset Gap nhưng còn Anisotropy  →  "
        "P3 (Mô-men bậc 2 / CORAL) làm phẳng phổ trị riêng, giảm mạnh Gram δ và tăng vượt trội Recall@1.",
        ha="center", va="center", fontsize=9.3, fontweight="bold", color=COLORS["text"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F1F5F9", edgecolor="#CBD5E1")
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overlaps = 0
    for idx_ax, ax in enumerate(fig.axes):
        texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
        bboxes = [t.get_window_extent(renderer=renderer) for t in texts]
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                if bboxes[i].overlaps(bboxes[j]):
                    overlaps += 1
                    print(f"[WARN] Overlap in ax {idx_ax}: '{texts[i].get_text()}' vs '{texts[j].get_text()}'")
    print(f"Total intra-axis text overlaps: {overlaps}")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure to: {out_path}")
    for k in keys:
        print(f"{k}: R@1={hd[k]['r1']:.2f}%, R@5={hd[k]['r5']:.2f}%, delta={hd[k]['delta']:.4f}, "
              f"pos={np.mean(hd[k]['pos_sim']):.3f}, neg={np.mean(hd[k]['neg_sim']):.3f}")


if __name__ == "__main__":
    main()
