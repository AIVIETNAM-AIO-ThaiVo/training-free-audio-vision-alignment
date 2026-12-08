"""Qualitative A2I retrieval strip for ICISN 2027 (final setting: centering + xcov-128, cosine).

Top-4 images per query are computed here with the final A2I model on Flickr-5k and read from
outputs/qualitative_media/images (all ids must exist locally). Rows are chosen so that every retrieved image is local.
Run from project root: py scripts/build_icisn_qualitative.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.compute_icisn_final import l2n  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "outputs" / "qualitative_media"
FIG = ROOT / "report" / "icisn2027" / "figures"
ROWS = [("3846547178", "Boat / surf"), ("11251040813", "Subway train"), ("14454409288", "Fireworks")]
GREEN, INK = "#0a8a3a", "#191919"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "pdf.fonttype": 42, "savefig.dpi": 300})
EMB = ROOT / "outputs" / "embeddings"
anc, flk = np.load(EMB / "anchor_embeddings.npz"), np.load(EMB / "flickr_embeddings.npz")
xt, yt = anc["X_text"].astype(float), anc["Y_text"].astype(float)
u, _, vt = np.linalg.svd((xt - xt.mean(0)).T @ (yt - yt.mean(0)))
a, im = flk["X_audio"].astype(float), flk["Y_image"].astype(float)
sim = l2n((a - a.mean(0)) @ u[:, :128]) @ l2n((im - im.mean(0)) @ vt.T[:, :128]).T
ids_all = pd.read_csv(EMB / "flickr_pairs_meta.csv", dtype=str)["pair_id"].tolist()

n_col, tw, th = 4, 1.62, 0.78          # thumbnail size in inches (~2:1, flat strip)
gap, lab = 0.05, 0.17                  # horizontal gap, label strip height
W = n_col * tw + (n_col - 1) * gap
H = len(ROWS) * (th + lab) + (len(ROWS) - 1) * 0.04
fig = plt.figure(figsize=(W, H))

for r, (qid, label) in enumerate(ROWS):
    j = ids_all.index(qid)
    ids = [ids_all[t] for t in np.argsort(-sim[j])[:4]]
    print(label, "paired rank", int(np.sum(sim[j] > sim[j, j]) + 1), ids)
    y_top = H - r * (th + lab + 0.04)
    fig.text(0.0, (y_top - lab * 0.5) / H, "♪ " + label, fontsize=8.5, color=INK, va="center",
             fontfamily=["DejaVu Sans"] if False else None)
    for c, iid in enumerate(ids):
        im = ImageOps.fit(Image.open(MEDIA / "images" / f"{iid}.jpg").convert("RGB"), (480, 231),
                          Image.Resampling.LANCZOS)
        x0 = c * (tw + gap)
        ax = fig.add_axes([x0 / W, (y_top - lab - th) / H, tw / W, th / H])
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "fig_icisn_qualitative_final.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(FIG / "fig_icisn_qualitative_final.png", bbox_inches="tight", pad_inches=0.01)
print("saved", FIG / "fig_icisn_qualitative_final.pdf")
