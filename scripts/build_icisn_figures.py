"""Figures for ICISN 2027 analysis section (reads outputs of src/compute_icisn_final.py).

Run from project root: py scripts/build_icisn_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "outputs" / "paper_metrics" / "icisn2027"
FIG = ROOT / "report" / "icisn2027" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
GREEN, VIOLET = "#008a17", "#6a4ce2"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7.5,
    "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.6,
    "legend.frameon": False, "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.dpi": 300,
})
summ = json.loads((M / "xcovpaper_summary.json").read_text())
KA, KI = summ["k_a2i"], summ["k_i2a"]


def panel(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------- Single analysis figure (4 panels) ----------------
cal = pd.read_csv(M / "xcovpaper_calibration_summary.csv")
sw = pd.read_csv(M / "xcovpaper_ksweep.csv")
sw = sw[sw.method == "xcov"]

from matplotlib.lines import Line2D
LEG = dict(fontsize=6, handlelength=1.6, labelspacing=0.3, columnspacing=0.9, handletextpad=0.5, borderaxespad=0.3)
fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.75), gridspec_kw={"wspace": 0.48})

# (a) hubness skewness, uncentered vs centered (k = 512), four tracks
ax = axs[0]
h1 = pd.read_csv(M / "final_h1_centering_hubness.csv")
tracks = [("Flickr-5k", "a2i"), ("Flickr-5k", "i2a"), ("AVE", "a2i"), ("AVE", "i2a")]
x = np.arange(len(tracks)); bw = 0.38
for off, cen, col, lab in ((-bw / 2 - 0.01, "uncentered", GRAY, "Uncentered"),
                           (bw / 2 + 0.01, "modality_zero", BLUE, "Centered")):
    vals = [float(h1[(h1.dataset == ds) & (h1.centering == cen)][f"{d}_skew"].iloc[0]) for ds, d in tracks]
    ax.bar(x + off, vals, width=bw, color=col, label=lab, zorder=3)
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6, color=INK)
ax.set_xticks(x, ["Flickr\nA2I", "Flickr\nI2A", "AVE\nA2I", "AVE\nI2A"])
ax.set_ylabel(r"Skewness of $N_{10}$ ($\downarrow$)")
ax.set_ylim(0, 14.5)
ax.grid(axis="x", visible=False)
panel(ax, "(a) Hubness")
ax.legend(loc="upper center", ncol=2, **{**LEG, "handlelength": 1.0})

# (b) inductive calibration
ax = axs[1]
ind = cal[cal.regime == "inductive"]
orc = cal[cal.regime == "oracle"].iloc[0]
unc = cal[cal.regime == "uncentered"].iloc[0]
for d, col, lab in (("a2i", BLUE, "A2I"), ("i2a", ORANGE, "I2A")):
    ax.errorbar(ind.n_cal, ind[f"map_{d}"], yerr=ind[f"map_{d}_std"], color=col, marker="o", ms=2.8,
                capsize=1.2, lw=1.2, label=lab)
    ax.axhline(orc[f"map_{d}"], color=col, ls="--", lw=0.8)
    ax.axhline(unc[f"map_{d}"], color=col, ls=":", lw=0.8)
ax.set_xscale("log")
ax.set_xlabel(r"$N_{\mathrm{cal}}$")
ax.set_ylabel("mAP (%)")
ax.set_ylim(2.3, 4.6)
panel(ax, "(b) Calibration, Flickr-4k")
h = [Line2D([], [], color=BLUE, marker="o", ms=2.8, lw=1.2), Line2D([], [], color=ORANGE, marker="o", ms=2.8, lw=1.2),
     Line2D([], [], color=INK2, ls="--", lw=0.8), Line2D([], [], color=INK2, ls=":", lw=0.8)]
ax.legend(h, ["A2I", "I2A", "Oracle", "Uncentered"], loc="center right", ncol=2, bbox_to_anchor=(1.0, 0.36), **LEG)

# (c) singular values of the centered-anchor cross-covariance
ax = axs[2]
spec = pd.read_csv(M / "xcovpaper_spectrum.csv")
ax.semilogy(spec.k, spec.sigma / spec.sigma.iloc[0], color=GREEN, lw=1.4)
ax.axvline(KA, color=INK2, lw=0.6, ls=":")
ax.text(KA + 8, 0.35, f"$k={KA}$", fontsize=6, color=INK2)
ax.set_xticks([0, 128, 256, 384, 512])
ax.set_xlim(0, 512); ax.set_ylim(1e-5, 1.5)
ax.set_xlabel("Index $i$")
ax.set_ylabel(r"$\sigma_i\,/\,\sigma_1$")
panel(ax, "(c) Cross-cov. spectrum")

# (d) mAP vs k
ax = axs[3]
for ds, mk, ls in (("Flickr-5k", "o", "-"), ("AVE", "s", "--")):
    s = sw[sw.dataset == ds].sort_values("k")
    dl = "Flickr" if ds.startswith("Flickr") else ds
    ax.plot(s.k, s.a2i_map, color=BLUE, marker=mk, ms=2.8, ls=ls, lw=1.2)
    ax.plot(s.k, s.i2a_map, color=ORANGE, marker=mk, ms=2.8, ls=ls, lw=1.2)
ax.set_xscale("log", base=2)
ax.set_xticks([16, 32, 64, 128, 256, 512], ["16", "32", "64", "128", "256", "512"])
ax.minorticks_off()
ax.set_xlabel("Subspace dimension $k$")
ax.set_ylabel("mAP (%)")
ax.set_ylim(1.4, 4.9)
panel(ax, "(d) mAP vs. $k$")
h = [Line2D([], [], color=BLUE, lw=1.2), Line2D([], [], color=ORANGE, lw=1.2),
     Line2D([], [], color=INK2, marker="o", ms=2.8, ls="-", lw=1.0), Line2D([], [], color=INK2, marker="s", ms=2.8, ls="--", lw=1.0)]
ax.legend(h, ["A2I", "I2A", "Flickr-5k", "AVE"], loc="upper center", ncol=2, **LEG)

save(fig, "fig_icisn_analysis_final")
print("saved", FIG / "fig_icisn_analysis_final.pdf")
