"""Generate the 4-panel analysis figure (assets/analysis.png) from results/*.csv.

Panels:
  (a) Gap: L2 distance between mapped audio and image centroids (Naive OP vs. Centered)
  (b) Hubness: Skewness of top-10 gallery occurrence counts (Uncentered vs. Centered)
  (c) Anchor coverage: Mean mAP vs. number of semantic families F (N=50F vs. fixed N=400)
  (d) Buffer size: In-domain vs. cross-domain unlabeled centering buffer size N_cal

Usage:
    python scripts/plot_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "assets" / "analysis.png"

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
GREEN = "#008a17"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8.5,
    "axes.titlesize": 9.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2, "axes.edgecolor": INK2, "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.7,
    "legend.frameon": False, "mathtext.fontset": "stix", "savefig.dpi": 300,
})
LEG = dict(fontsize=7.0, handlelength=1.6, labelspacing=0.3, columnspacing=0.9, handletextpad=0.5, borderaxespad=0.3)
MK = {"Flickr-5k": ("o", "-"), "AVE": ("s", "--")}
KW = dict(ms=3.5, lw=1.4)


def main() -> None:
    fig, axs = plt.subplots(1, 4, figsize=(11.2, 2.75), gridspec_kw={"wspace": 0.38, "width_ratios": [0.6, 1.05, 1.0, 1.0]})
    t = pd.read_csv(RES / "ablation_4config.csv")

    # (a) Modality gap
    ax = axs[0]
    xb, bw = np.arange(2), 0.38
    for off, cfg, col in ((-bw / 2 - 0.01, "Naive OP", GRAY), (bw / 2 + 0.01, "Centering only", BLUE)):
        vals = [float(t[(t.benchmark == b) & (t.config == cfg)]["gap_l2"].iloc[0]) for b in ("Flickr-5k", "AVE")]
        ax.bar(xb + off, vals, width=bw, color=col, zorder=3)
        for xi, v in zip(xb + off, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.set_xticks(xb, ["Flickr", "AVE"])
    ax.set_ylabel("Centroid distance")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="x", visible=False)
    ax.set_title("(a) Gap", loc="left", fontweight="bold")

    # (b) Hubness
    ax = axs[1]
    tracks = [("Flickr-5k", "a2i"), ("Flickr-5k", "i2a"), ("AVE", "a2i"), ("AVE", "i2a")]
    x = np.arange(len(tracks))
    for off, cfg, col, lab in ((-bw / 2 - 0.01, "Naive OP", GRAY, "Uncentered"), (bw / 2 + 0.01, "Centering only", BLUE, "Centered")):
        vals = [float(t[(t.benchmark == b) & (t.config == cfg)][f"skew_{d}"].iloc[0]) for b, d in tracks]
        ax.bar(x + off, vals, width=bw, color=col, label=lab, zorder=3)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.set_xticks(x, ["Flickr\nA2I", "Flickr\nI2A", "AVE\nA2I", "AVE\nI2A"])
    ax.set_ylabel(r"Skewness of $N_{10}$ ($\downarrow$)")
    ax.set_ylim(0, 15.8)
    ax.grid(axis="x", visible=False)
    ax.set_title("(b) Hubness", loc="left", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, **{**LEG, "handlelength": 1.0})

    # (c) Anchor coverage
    ax = axs[2]
    s = pd.read_csv(RES / "family_sat_sweep_summary.csv")
    for reg, col in (("unconstrained", GREEN), ("fixed_N400", ORANGE)):
        for b, (m, ls) in MK.items():
            r = s[(s.regime == reg) & (s.benchmark == b)].sort_values("n_families")
            ax.plot(r.n_families, r.map_mean_mean, color=col, marker=m, ls=ls, **KW)
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48])
    ax.set_xlabel("Semantic families $F$")
    ax.set_ylabel("mAP (%)")
    ax.set_ylim(0, 4.8)
    ax.set_title("(c) Anchor coverage", loc="left", fontweight="bold")
    h = [
        Line2D([], [], color=GREEN, lw=1.4),
        Line2D([], [], color=ORANGE, lw=1.4),
        Line2D([], [], color=INK2, marker="o", ms=3.5, ls="-", lw=1.1),
        Line2D([], [], color=INK2, marker="s", ms=3.5, ls="--", lw=1.1),
    ]
    ax.legend(h, ["$N = 50F$", "$N = 400$", "Flickr-5k", "AVE"], loc="lower right", ncol=1, **LEG)

    # (d) Buffer size
    ax = axs[3]
    c = pd.read_csv(RES / "exp03_ncal_curves.csv")
    for tr, b in (("AVE -> Flickr-5k", "Flickr-5k"), ("Flickr-5k -> AVE", "AVE")):
        m, ls = MK[b]
        r = c[c.transfer == tr]
        for reg, col in (("In-Domain Inductive", BLUE), ("Cross-Domain", ORANGE)):
            q = r[r.regime == reg].sort_values("n_cal")
            ax.plot(q.n_cal, q.mean_map_mean, color=col, marker=m, ls=ls, **KW)
        ax.axhline(float(r[r.regime == "Uncentered"].mean_map_mean.iloc[0]), color=GRAY, ls=ls, lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel(r"Buffer size $N_{\mathrm{cal}}$")
    ax.set_ylabel("mAP (%)")
    ax.set_ylim(2.5, 5.1)
    ax.set_title("(d) Buffer size", loc="left", fontweight="bold")
    h = [Line2D([], [], color=BLUE, lw=1.4), Line2D([], [], color=ORANGE, lw=1.4)]
    ax.legend(h, ["In-domain", "Cross-domain"], loc="lower right", bbox_to_anchor=(1.0, 0.30), **LEG)
    ax.text(27, 3.24, "Uncentered", fontsize=6.8, color=INK2)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    print("Saved", OUT)


if __name__ == "__main__":
    main()
