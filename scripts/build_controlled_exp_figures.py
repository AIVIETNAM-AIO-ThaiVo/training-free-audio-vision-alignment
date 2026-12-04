from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "outputs" / "paper_metrics"
BIDIR_DIR = ROOT / "outputs" / "bidirectional"
OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "orange": "#D97757",       # OP primary / mAP
    "deep_orange": "#B85334",
    "sage": "#6E9C82",         # OP secondary / I2A
    "deep_sage": "#457359",
    "blue": "#5B7FA6",         # OLS primary / R@5
    "deep_blue": "#3B5E82",
    "ochre": "#D4A359",        # R@1
    "plum": "#8E7AB5",         # Secondary accent
    "stone": "#A8A29E",
    "peach": "#F5D5C0",
    "pastel_sage": "#CFE3D6",
    "pastel_blue": "#D6E4F0",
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
        "legend.fontsize": 8.2,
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
            bb = (
                txt.get_bbox_patch().get_window_extent(renderer)
                if txt.get_bbox_patch() is not None
                else txt.get_window_extent(renderer)
            )
            bb = matplotlib.transforms.Bbox.from_extents(
                bb.x0 + 1.5, bb.y0 + 1.5, bb.x1 - 1.5, bb.y1 - 1.5
            )
            boxes.append((txt.get_text().strip().replace("\n", " ")[:28], bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps += 1
                    print(f"[OVERLAP][{name}][ax{idx}] '{boxes[i][0]}' vs '{boxes[j][0]}'")
    print(f"[QA][{name}] Text overlap count: {overlaps}")
    return overlaps


def save_fig(fig: plt.Figure, stem: str) -> int:
    ov = check_overlaps(fig, stem)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, facecolor="#FFFFFF")
    fig.savefig(OUT_DIR / f"{stem}.pdf", facecolor="#FFFFFF")
    plt.close(fig)
    return ov


# ---------------------------------------------------------------------------
# 1. Best OLS vs. Best Orthogonal Procrustes (Head-to-Head, 5,000 Gallery)
# ---------------------------------------------------------------------------
def build_fig_best_ols_vs_op() -> int:
    df_lin = pd.read_csv(PAPER_DIR / "ols_vs_procrustes_5000.csv")
    df_pca = pd.read_csv(PAPER_DIR / "ols_vs_procrustes_pca_k.csv")

    ols_512 = df_lin[df_lin["method"] == "OLS | modality_mean_zero (512d)"].iloc[0]
    ols_best_a2i = df_pca[df_pca["solver"] == "OLS"].sort_values("a2i_map", ascending=False).iloc[0]
    ols_best_i2a = df_pca[df_pca["solver"] == "OLS"].sort_values("i2a_map", ascending=False).iloc[0]

    op_512 = df_lin[df_lin["method"] == "Orthogonal Procrustes | modality_mean_zero (512d)"].iloc[0]
    op_best_a2i = df_pca[df_pca["solver"] == "Orthogonal Procrustes"].sort_values("a2i_map", ascending=False).iloc[0]
    op_best_i2a = df_pca[df_pca["solver"] == "Orthogonal Procrustes"].sort_values("i2a_map", ascending=False).iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.15), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.18, wspace=0.18)

    panels = [
        (
            axes[0], "a2i", "A. Audio → Image (5,000 Flickr-SoundNet Pairs)", 5.20,
            [
                ("OLS 512-d\n(Full-Rank)", ols_512),
                (f"Best OLS\n(PCA-{int(ols_best_a2i['k'])})", ols_best_a2i),
                ("OP 512-d\n(Full-Rank)", op_512),
                (f"Best OP\n(PCA-{int(op_best_a2i['k'])})", op_best_a2i),
            ],
        ),
        (
            axes[1], "i2a", "B. Image → Audio (5,000 Flickr-SoundNet Pairs)", 5.20,
            [
                ("OLS 512-d\n(Full-Rank)", ols_512),
                (f"Best OLS\n(PCA-{int(ols_best_i2a['k'])})", ols_best_i2a),
                ("OP 512-d\n(Full-Rank)", op_512),
                (f"Best OP\n(PCA-{int(op_best_i2a['k'])})", op_best_i2a),
            ],
        ),
    ]

    for ax, prefix, title, ymax, items in panels:
        ax.grid(True, axis="y", color=COLORS["grid"], lw=0.75, zorder=0)
        ax.axvspan(-0.45, 0.45, color=COLORS["linen"], alpha=0.95, zorder=0)
        ax.axvspan(2.55, 3.45, color=COLORS["peach"], alpha=0.30, zorder=0)
        ax.axvline(1.5, color=COLORS["spine"], ls="--", lw=1.1, zorder=2)

        x = np.arange(len(items))
        w = 0.25
        r1 = [row[f"{prefix}_r1"] * 100.0 for _, row in items]
        r5 = [row[f"{prefix}_r5"] * 100.0 for _, row in items]
        mp = [row[f"{prefix}_map"] * 100.0 for _, row in items]

        b1 = ax.bar(x - w, r1, width=w, color=COLORS["ochre"], edgecolor="none", label="Recall@1 (%)", zorder=3)
        b2 = ax.bar(x, r5, width=w, color=COLORS["blue"], edgecolor="none", label="Recall@5 (%)", zorder=3)
        b3 = ax.bar(x + w, mp, width=w, color=COLORS["orange"], edgecolor="none", label="mAP (%)", zorder=3)

        for bars in (b1, b2, b3):
            for bar in bars:
                v = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0, v + ymax * 0.018,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7.9, color=COLORS["black"], zorder=6,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in items])
        ax.set_ylim(0, ymax)
        ax.set_yticks([0, 1, 2, 3, 4, 5])
        ax.set_ylabel("Retrieval Score (%)")
        ax.set_title(title, loc="left", pad=10)
        ax.legend(loc="upper left", ncol=1, framealpha=0.96)


    return save_fig(fig, "fig_exp3_best_ols_vs_op")


# ---------------------------------------------------------------------------
# 2. Controlled Ablation 1: Centering Method (Fixed PCA-128 & N=10,192)
# ---------------------------------------------------------------------------
def build_fig_ablation_centering() -> int:
    df = pd.read_csv(PAPER_DIR / "controlled_centering_ols_vs_op.csv")
    sub = df[df["k"] == 128].copy()

    order = ["uncentered", "anchor_mean", "modality_readd", "modality_zero"]
    labels = ["Uncentered", "Anchor\nMean", "Modality\n(+Re-add)", "Modality\nZero-Mean"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.15), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.18, wspace=0.18)

    panels = [
        (axes[0], "a2i", "A. Audio → Image (Fixed PCA-128, N = 10,192)", 4.65),
        (axes[1], "i2a", "B. Image → Audio (Fixed PCA-128, N = 10,192)", 4.65),
    ]

    for ax, prefix, title, ymax in panels:
        ax.grid(True, axis="y", color=COLORS["grid"], lw=0.75, zorder=0)
        ax.axvspan(2.55, 3.45, color=COLORS["peach"], alpha=0.30, zorder=0)

        x = np.arange(len(order))
        w = 0.19
        ols_sub = sub[sub["solver"] == "OLS"].set_index("centering").loc[order]
        op_sub = sub[sub["solver"] == "OP"].set_index("centering").loc[order]

        b1 = ax.bar(x - 1.5 * w, ols_sub[f"{prefix}_map"] * 100, width=w, color="#9BB5CE", edgecolor="none", label="OLS mAP", zorder=3)
        b2 = ax.bar(x - 0.5 * w, op_sub[f"{prefix}_map"] * 100, width=w, color=COLORS["orange"], edgecolor="none", label="OP mAP", zorder=3)
        b3 = ax.bar(x + 0.5 * w, ols_sub[f"{prefix}_r5"] * 100, width=w, color=COLORS["blue"], edgecolor="none", label="OLS R@5", zorder=3)
        b4 = ax.bar(x + 1.5 * w, op_sub[f"{prefix}_r5"] * 100, width=w, color=COLORS["sage"], edgecolor="none", label="OP R@5", zorder=3)

        for bars in (b1, b2, b3, b4):
            for bar in bars:
                v = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0, v + ymax * 0.018,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, color=COLORS["black"], zorder=6,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, ymax)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_ylabel("Retrieval Score (%)")
        ax.set_title(title, loc="left", pad=10)
        ax.legend(loc="upper left", ncol=2)


    return save_fig(fig, "fig_exp4_ablation_centering")


# ---------------------------------------------------------------------------
# 3. Controlled Ablation 2: PCA Subspace Dimension k (Fixed Modality Zero & N=10,192)
# ---------------------------------------------------------------------------
def build_fig_ablation_pca() -> int:
    df = pd.read_csv(PAPER_DIR / "ols_vs_procrustes_pca_k.csv")
    ols = df[df["solver"] == "OLS"].sort_values("k")
    op = df[df["solver"] == "Orthogonal Procrustes"].sort_values("k")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.05), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.16, wspace=0.18)

    panels = [
        (axes[0], "a2i", "A. Audio → Image (Fixed Modality Zero-Mean, N = 10,192)", 128, 4.65),
        (axes[1], "i2a", "B. Image → Audio (Fixed Modality Zero-Mean, N = 10,192)", 384, 4.65),
    ]

    for ax, prefix, title, peak_k, ymax in panels:
        ax.grid(True, axis="both", color=COLORS["grid"], lw=0.75, zorder=0)
        ax.axvspan(64, 192, color=COLORS["peach"], alpha=0.25, zorder=0)
        ax.axvline(peak_k, color=COLORS["deep_orange"], ls=":", lw=1.3, zorder=2)

        ax.plot(op["k"], op[f"{prefix}_map"] * 100, color=COLORS["orange"], marker="o", lw=2.3, ms=5.5, label="OP mAP (%)", zorder=4)
        ax.plot(ols["k"], ols[f"{prefix}_map"] * 100, color=COLORS["blue"], marker="s", ls="--", lw=2.0, ms=5.0, label="OLS mAP (%)", zorder=4)
        ax.plot(op["k"], op[f"{prefix}_r5"] * 100, color=COLORS["sage"], marker="^", lw=2.0, ms=5.2, label="OP R@5 (%)", zorder=3)
        ax.plot(ols["k"], ols[f"{prefix}_r5"] * 100, color=COLORS["stone"], marker="D", ls=":", lw=1.7, ms=4.4, label="OLS R@5 (%)", zorder=3)

        ax.set_xlim(0, 535)
        ax.set_xticks([16, 64, 128, 192, 256, 384, 512])
        ax.set_ylim(0, ymax)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlabel("PCA Subspace Dimension $k$")
        ax.set_ylabel("Retrieval Score (%)")
        ax.set_title(title, loc="left", pad=10)
        ax.legend(loc="lower left", ncol=2)

        # Concise callout on OLS tail collapse
        ols_512_val = ols[ols["k"] == 512][f"{prefix}_map"].values[0] * 100.0
        ax.annotate(
            f"OLS tail collapse\n(512-d: {ols_512_val:.2f}% mAP)",
            xy=(512, ols_512_val + 0.08),
            xytext=(340, 0.95),
            fontsize=7.9, color=COLORS["black"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor=COLORS["linen"], edgecolor="none"),
            arrowprops=dict(arrowstyle="->", color=COLORS["black"], lw=1.1),
            zorder=6,
        )


    return save_fig(fig, "fig_exp5_ablation_pca")


# ---------------------------------------------------------------------------
# 4. Controlled Ablation 3: Anchor Sample Size N (Fixed PCA-128 & Modality Zero)
# ---------------------------------------------------------------------------
def build_fig_ablation_anchors() -> int:
    df = pd.read_csv(PAPER_DIR / "controlled_anchor_n_ols_vs_op.csv")
    # Use fit_order for full curve + show random seed mean/std where available
    fo = df[df["sampling"] == "fit_order"].copy()
    rand = df[df["sampling"] == "random"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.35), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.81, bottom=0.15, wspace=0.18)

    panels = [
        (axes[0], "a2i", "A. Audio → Image (Fixed PCA-128, Modality Zero-Mean)", 4.60),
        (axes[1], "i2a", "B. Image → Audio (Fixed PCA-128, Modality Zero-Mean)", 4.60),
    ]
    xticks = [250, 500, 1000, 2000, 4000, 8000, 10192]

    for ax, prefix, title, ymax in panels:
        ax.grid(True, which="major", color=COLORS["grid"], lw=0.75, zorder=0)
        ax.axvspan(2000, 4000, color=COLORS["peach"], alpha=0.35, zorder=0, label="Saturation zone (2k–4k)")

        for solver, col_map, col_r5, ls_map, mk in [
            ("OP", COLORS["orange"], COLORS["sage"], "-", "o"),
            ("OLS", COLORS["blue"], COLORS["stone"], "--", "s"),
        ]:
            s_fo = fo[fo["solver"] == solver].sort_values("n_anchors")
            ax.plot(s_fo["n_anchors"], s_fo[f"{prefix}_map"] * 100, color=col_map, ls=ls_map, marker=mk, lw=2.2, ms=5.2, label=f"{solver} mAP (%)", zorder=4)
            ax.plot(s_fo["n_anchors"], s_fo[f"{prefix}_r5"] * 100, color=col_r5, ls=ls_map, marker="^" if solver == "OP" else "D", lw=1.8, ms=4.6, label=f"{solver} R@5 (%)", zorder=3)

            # Add subtle 3-seed std band on mAP
            s_r = rand[rand["solver"] == solver].groupby("n_anchors")[f"{prefix}_map"].agg(["mean", "std"]).reset_index()
            ax.fill_between(
                s_r["n_anchors"],
                (s_r["mean"] - s_r["std"]) * 100,
                (s_r["mean"] + s_r["std"]) * 100,
                color=col_map, alpha=0.12, zorder=1,
            )

        ax.set_xscale("log")
        ax.set_xticks(xticks)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xticklabels(["250", "500", "1k", "2k", "4k", "8k", "10.2k"])
        ax.set_ylim(1.1, ymax)
        ax.set_xlabel("Number of Generic Text Anchors $N$ (log scale)")
        ax.set_ylabel("Retrieval Score (%)")
        ax.set_title(title, loc="left", pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.98),
        ncol=5, frameon=True, fontsize=8.3, columnspacing=1.2,
    )
    return save_fig(fig, "fig_exp6_ablation_anchors")


# ---------------------------------------------------------------------------
# 5. Inductive Calibration Split Test & N_cal Saturation (1x2 Compact)
# ---------------------------------------------------------------------------
def build_fig_calibration_split() -> int:
    df_cal = pd.read_csv(PAPER_DIR / "ols_vs_procrustes_calsplit.csv")
    df_sw = pd.read_csv(BIDIR_DIR / "calibration_ncal_sweep_bidir.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.05), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.17, wspace=0.19)

    # Panel A: Inductive Cal-1000 vs Transductive Oracle-4000 (mAP, 5 seeds)
    ax1.grid(True, axis="y", color=COLORS["grid"], lw=0.75, zorder=0)
    archs = [
        ("OP 512-d\n(A2I)", "512d_modality_zero", "a2i"),
        ("OP PCA-128\n(A2I)", "pca128_modality_kspace", "a2i"),
        ("OP 512-d\n(I2A)", "512d_modality_zero", "i2a"),
        ("OP PCA-192\n(I2A)", "pca192_modality_kspace", "i2a"),
    ]
    op_df = df_cal[df_cal["solver"] == "Orthogonal Procrustes"]
    ind_m, ind_s, ora_m, ora_s = [], [], [], []
    for _, arch, pref in archs:
        ri = op_df[(op_df["arch"] == arch) & (op_df["regime"] == "inductive_cal1000_test4000")].iloc[0]
        rt = op_df[(op_df["arch"] == arch) & (op_df["regime"] == "transductive_oracle_test4000")].iloc[0]
        ind_m.append(ri[f"{pref}_map_mean"] * 100)
        ind_s.append(ri[f"{pref}_map_std"] * 100)
        ora_m.append(rt[f"{pref}_map_mean"] * 100)
        ora_s.append(rt[f"{pref}_map_std"] * 100)

    x = np.arange(len(archs))
    w = 0.34
    ek = dict(elinewidth=1.0, ecolor=COLORS["black"], capsize=2.8)
    b1 = ax1.bar(x - w / 2, ind_m, width=w, yerr=ind_s, error_kw=ek, color=COLORS["blue"], edgecolor="none", label="Inductive (Cal-1,000)", zorder=3)
    b2 = ax1.bar(x + w / 2, ora_m, width=w, yerr=ora_s, error_kw=ek, color=COLORS["orange"], edgecolor="none", label="Transductive Oracle (4,000)", zorder=3)
    for bars, errs in [(b1, ind_s), (b2, ora_s)]:
        for bar, er in zip(bars, errs):
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + er + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color=COLORS["black"], zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels([a[0] for a in archs])
    ax1.set_ylim(0, 5.20)
    ax1.set_ylabel("mAP (%) on 4,000 Disjoint Test Pairs")
    ax1.set_title("A. Inductive Cal-1,000 vs. Transductive Oracle (5 Seeds)", loc="left", pad=10)
    ax1.legend(loc="upper left")

    # Panel B: N_cal sensitivity sweep (mAP, 5 seeds)
    ax2.grid(True, which="major", color=COLORS["grid"], lw=0.75, zorder=0)
    ax2.axvline(100, color=COLORS["deep_orange"], ls=":", lw=1.3, zorder=2)
    sw_agg = df_sw.groupby(["arch", "n_cal"])[["a2i_map", "i2a_map"]].agg(["mean", "std"]).reset_index()
    sw_agg.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in sw_agg.columns]

    series = [
        ("512d_centered_zero", "i2a", "OP 512-d (I2A)", COLORS["sage"], "-", "s"),
        ("pca128_kspace", "a2i", "OP PCA-128 (A2I)", COLORS["orange"], "-", "o"),
        ("512d_centered_zero", "a2i", "OP 512-d (A2I)", COLORS["blue"], "--", "^"),
    ]
    for arch, pref, lbl, col, ls, mk in series:
        s = sw_agg[sw_agg["arch"] == arch].sort_values("n_cal")
        xs = s["n_cal"].to_numpy()
        ys = s[f"{pref}_map_mean"].to_numpy() * 100
        sd = s[f"{pref}_map_std"].to_numpy() * 100
        ax2.fill_between(xs, ys - sd, ys + sd, color=col, alpha=0.12, zorder=1)
        ax2.plot(xs, ys, color=col, ls=ls, marker=mk, lw=2.1, ms=5.2, label=lbl, zorder=4)

    ax2.text(
        112, 3.34, "Saturates at\nN_cal = 100",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color=COLORS["black"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=COLORS["linen"], edgecolor="none"), zorder=6,
    )
    ax2.set_xscale("log")
    ax2.set_xticks([25, 50, 100, 250, 500, 1000])
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_xticklabels(["25", "50", "100", "250", "500", "1,000"])
    ax2.set_ylim(3.15, 4.55)
    ax2.set_xlabel("Unlabeled Calibration Set Size $N_{\\mathrm{cal}}$ (log scale)")
    ax2.set_ylabel("mAP (%) on 4,000 Disjoint Test Pairs")
    ax2.set_title("B. Unlabeled Calibration Sample Efficiency", loc="left", pad=10)
    ax2.legend(loc="lower right")


    return save_fig(fig, "fig_exp7_calibration_split")


def main() -> None:
    apply_style()
    tot = 0
    tot += build_fig_best_ols_vs_op()
    tot += build_fig_ablation_centering()
    tot += build_fig_ablation_pca()
    tot += build_fig_ablation_anchors()
    tot += build_fig_calibration_split()
    print(f"ALL 5 CONTROLLED FIGURES DONE | Total overlaps: {tot}")


if __name__ == "__main__":
    main()
