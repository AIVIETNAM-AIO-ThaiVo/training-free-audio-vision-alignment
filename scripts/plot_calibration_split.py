from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def check_text_overlaps(fig: plt.Figure, axes: list[plt.Axes]) -> list[tuple[str, str]]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overlaps: list[tuple[str, str]] = []
    for ax_idx, ax in enumerate(axes):
        texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
        boxes = []
        for t in texts:
            patch = t.get_bbox_patch()
            bb = patch.get_window_extent(renderer) if patch is not None else t.get_window_extent(renderer)
            boxes.append((t.get_text().replace("\n", " "), bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps.append((f"ax{ax_idx}:{boxes[i][0]}", f"ax{ax_idx}:{boxes[j][0]}"))
    return overlaps


def main() -> None:
    job_out = Path(".krun/jobs/20261202-055152-13fffb/output/krun_outputs/outputs")
    fig_dir = Path("figures/procrustes_ablation_20261202")
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_sum = pd.read_csv(job_out / "calibration_split_summary.csv")
    df_sweep = pd.read_csv(job_out / "calibration_ncal_sweep.csv")
    df_diag = pd.read_csv(job_out / "calibration_centroid_diagnostics.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)
    plt.subplots_adjust(left=0.05, right=0.985, top=0.77, bottom=0.16, wspace=0.26)

    # Colors
    c_base = "#94A3B8"
    c_ind = "#2563EB"       # Royal Blue (Inductive Cal-1000)
    c_tra = "#F97316"       # Vivid Orange (Transductive Oracle-4000)
    c_pca128 = "#0F766E"    # Teal
    c_512 = "#2563EB"       # Blue
    c_pca192 = "#7C3AED"    # Purple

    # -------------------------------------------------------------------------
    # Panel A: Inductive (Cal-1000) vs Transductive Oracle (Test-4000) on R@10
    # -------------------------------------------------------------------------
    ax = axes[0]
    groups = [
        ("Uncentered\n(512-d)", "512d_uncentered", "baseline_uncentered_4000", None),
        ("Anchor Mean\n(512-d)", "512d_anchor_mean", "baseline_anchor_mean_4000", None),
        ("512-d Zero\nCentered", "512d_centered_zero", "inductive_cal1000_test4000", "transductive_oracle_test4000"),
        ("PCA-128\n(k-space)", "pca128_kspace", "inductive_cal1000_test4000", "transductive_oracle_test4000"),
        ("PCA-192\n(k-space)", "pca192_kspace", "inductive_cal1000_test4000", "transductive_oracle_test4000"),
    ]

    def get_row(arch: str, regime: str) -> pd.Series:
        return df_sum[(df_sum["arch"] == arch) & (df_sum["regime"] == regime)].iloc[0]

    x = np.arange(len(groups))
    w = 0.34
    for i, (label, arch, reg1, reg2) in enumerate(groups):
        r1 = get_row(arch, reg1)
        val1 = r1["recall_at_10_mean"] * 100
        err1 = r1["recall_at_10_std"] * 100
        if reg2 is None:
            ax.bar(x[i], val1, width=0.52, color=c_base, edgecolor="#475569", linewidth=0.7,
                   yerr=err1, capsize=3, error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
                   zorder=3, label="Baseline (0% target info)" if i == 0 else None)
            ax.text(x[i], val1 + err1 + 0.18, f"{val1:.2f}%", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color="#334155", zorder=6)
        else:
            r2 = get_row(arch, reg2)
            val2 = r2["recall_at_10_mean"] * 100
            err2 = r2["recall_at_10_std"] * 100
            ax.bar(x[i] - w / 2, val1, width=w, color=c_ind, edgecolor="#1E40AF", linewidth=0.7,
                   yerr=err1, capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#1E3A8A"},
                   zorder=3, label="Inductive (Cal-1000)" if i == 2 else None)
            ax.bar(x[i] + w / 2, val2, width=w, color=c_tra, edgecolor="#C2410C", linewidth=0.7,
                   yerr=err2, capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#9A3412"},
                   zorder=3, label="Transductive Oracle (4000)" if i == 2 else None)
            ax.text(x[i] - w / 2, val1 + err1 + 0.18, f"{val1:.2f}", ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color="#1E40AF", zorder=6)
            ax.text(x[i] + w / 2, val2 + err2 + 0.18, f"{val2:.2f}", ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color="#C2410C", zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax.set_ylabel("Recall@10 (%) on 4,000 Test Pairs")
    ax.set_ylim(0, 9.8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("A. Inductive vs Transductive (R@10)", pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0)

    # -------------------------------------------------------------------------
    # Helper for Panel B & C: N_cal Sweep
    # -------------------------------------------------------------------------
    sweep_agg = (
        df_sweep.groupby(["arch", "n_cal"])[["mrr", "recall_at_10"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    sweep_agg.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in sweep_agg.columns]
    ncal_ticks = [25, 50, 100, 250, 500, 1000]

    def plot_sweep(ax_cur: plt.Axes, metric: str, ylabel: str, title: str, ylim: tuple[float, float]) -> None:
        configs = [
            ("pca128_kspace", "PCA-128 (k-space)", c_pca128, "o"),
            ("pca192_kspace", "PCA-192 (k-space)", c_pca192, "s"),
            ("512d_centered_zero", "512-d Centered (Zero)", c_512, "^"),
        ]
        for arch, lbl, col, mk in configs:
            sub = sweep_agg[sweep_agg["arch"] == arch].sort_values("n_cal")
            xs = sub["n_cal"].to_numpy()
            ys = sub[f"{metric}_mean"].to_numpy() * 100
            sd = sub[f"{metric}_std"].to_numpy() * 100
            ax_cur.fill_between(xs, ys - sd, ys + sd, color=col, alpha=0.12, zorder=1)
            ax_cur.plot(xs, ys, marker=mk, markersize=5.5, linewidth=2.0, color=col, label=lbl, zorder=4)

            # Transductive oracle horizontal reference for PCA-128 only to keep plot clean
            if arch == "pca128_kspace":
                ora = get_row(arch, "transductive_oracle_test4000")[f"{metric}_mean"] * 100
                ax_cur.axhline(ora, color=c_pca128, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2,
                               label=f"PCA-128 Oracle ({ora:.2f}%)")

        # Anchor mean baseline
        base_val = get_row("512d_anchor_mean", "baseline_anchor_mean_4000")[f"{metric}_mean"] * 100
        ax_cur.axhline(base_val, color="#64748B", linestyle=":", linewidth=1.3, zorder=2,
                       label=f"Anchor Mean Base ({base_val:.2f}%)")

        ax_cur.set_xscale("log")
        ax_cur.set_xticks(ncal_ticks)
        ax_cur.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax_cur.set_xticklabels([str(v) for v in ncal_ticks], fontsize=8.5)
        ax_cur.set_xlabel("Unlabeled Calibration Size $N_{cal}$ (log scale)")
        ax_cur.set_ylabel(ylabel)
        ax_cur.set_ylim(*ylim)
        ax_cur.grid(True, which="major", linestyle="--", alpha=0.7, zorder=0)
        ax_cur.spines["top"].set_visible(False)
        ax_cur.spines["right"].set_visible(False)
        ax_cur.set_title(title, pad=10)
        ax_cur.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6)

    plot_sweep(
        axes[1],
        metric="mrr",
        ylabel="MRR (%) on 4,000 Test Pairs",
        title="B. Calibration Size Sensitivity (MRR)",
        ylim=(2.15, 3.85),
    )
    plot_sweep(
        axes[2],
        metric="recall_at_10",
        ylabel="Recall@10 (%) on 4,000 Test Pairs",
        title="C. Calibration Size Sensitivity (R@10)",
        ylim=(4.8, 8.9),
    )

    # Global title and callout banner outside plot area
    mu_a_cos = df_diag["audio_mu_cos"].mean()
    mu_i_cos = df_diag["image_mu_cos"].mean()
    fig.suptitle(
        "Calibration Split Test: Inductive Cone-Offset Removal Matches Transductive Oracle",
        fontsize=13.5, fontweight="bold", y=0.96, color="#0F172A",
    )
    fig.text(
        0.5, 0.875,
        f"Flickr-SoundNet (1,000 Unlabeled Cal / 4,000 Disjoint Test, 5 seeds)  |  "
        f"Centroid Cosine (Cal vs Test): Audio = {mu_a_cos:.4f}, Image = {mu_i_cos:.4f}  |  "
        f"PCA-128 Paired ΔMRR = -0.001 pp (Inductive 3.49% vs Oracle 3.49%)",
        ha="center", va="center", fontsize=9.0, color="#334155",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9),
    )

    overlaps = check_text_overlaps(fig, list(axes))
    print("Text overlaps detected:", overlaps)
    out_path = fig_dir / "fig5_calibration_split_test.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
