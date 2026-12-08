"""ICISN 2027: paired bootstrap of the PCA effect on R@1 / R@5.

PCA effect = (with PCA at the selected k) - (all 512 dims), with and without centering.
Per-query hit indicators are resampled jointly (same queries for both systems), 10,000 resamples.
Reports the mean difference, 95% percentile CI, and a two-sided bootstrap p-value.

Run from project root:  py -m src.compute_icisn_pca_boot
Writes outputs/paper_metrics/icisn2027/final_pca_boot.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.compute_icisn_final import EMB, OUT, Bridge, l2n, pcs, procrustes

N_B = 10000
KA, KI = 128, 192


def ranks(a, b):
    m = l2n(a) @ l2n(b).T
    d = np.diag(m)
    return np.sum(m > d[:, None], axis=1) + 1, np.sum(m.T > d[:, None], axis=1) + 1


def boot(h1, h2, seed=0):
    diff = h1.astype(float) - h2.astype(float)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(N_B)
    for i in range(0, N_B, 1000):
        idx = rng.integers(0, n, size=(1000, n))
        means[i:i + 1000] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5]) * 100
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return diff.mean() * 100, lo, hi, min(max(p, 1.0 / N_B), 1.0)


def main():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    xt, yt = anc["X_text"].astype(np.float64), anc["Y_text"].astype(np.float64)
    br = Bridge(xt, yt)
    _, vxu = pcs(xt); _, vyu = pcs(yt)
    data = {"Flickr-5k": (flk["X_audio"].astype(np.float64), flk["Y_image"].astype(np.float64)),
            "AVE": (ave["X_audio_full"].astype(np.float64), ave["Y_image_mean5"].astype(np.float64))}

    def proj(xa, yi, k, centered):
        if centered:
            vx, vy, w = br.maps[k]
            return (xa - xa.mean(0, keepdims=True)) @ vx @ w, (yi - yi.mean(0, keepdims=True)) @ vy
        if k == 512:
            return xa @ br.w_unc, yi
        vxk, vyk = vxu[:, :k], vyu[:, :k]
        return xa @ vxk @ procrustes(xt @ vxk, yt @ vyk), yi @ vyk

    rows = []
    for ds, (xa, yi) in data.items():
        for centered in (True, False):
            for direction, k in (("a2i", KA), ("i2a", KI)):
                ra = ranks(*proj(xa, yi, k, centered))
                rb = ranks(*proj(xa, yi, 512, centered))
                ra, rb = (ra[0], rb[0]) if direction == "a2i" else (ra[1], rb[1])
                for met, thr in (("R@1", 1), ("R@5", 5)):
                    d, lo, hi, p = boot(ra <= thr, rb <= thr)
                    rows.append({"dataset": ds, "centered": centered, "direction": direction, "k": k,
                                 "metric": met, "pca": (ra <= thr).mean() * 100, "full512": (rb <= thr).mean() * 100,
                                 "diff": d, "ci_lo": lo, "ci_hi": hi, "p": p,
                                 "sig": bool(lo > 0 or hi < 0)})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "final_pca_boot.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
