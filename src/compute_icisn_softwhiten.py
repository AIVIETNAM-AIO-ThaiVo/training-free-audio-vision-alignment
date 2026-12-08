"""ICISN 2027: soft power-law whitening x~ <- x~ (Sigma + lam I)^-alpha before PCA-k + Procrustes.

Sigma is the covariance of the centered text anchors of each modality (fit-time statistic); the same matrix is
applied to anchors and test items. lam = lam_rel * mean eigenvalue. alpha = 0 is the baseline.
Run: py -m src.compute_icisn_softwhiten   ->  outputs/paper_metrics/icisn2027/final_softwhiten.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.compute_icisn_final import EMB, OUT, pcs, perm_p, procrustes, rank_metrics

KA, KI = 128, 192
ALPHAS = (0.1, 0.15, 0.2, 0.25)
LAMS = (1e-3, 1e-2, 1e-1)


def whitener(xc, alpha, lam_rel):
    s, v = pcs(xc)
    ev = s ** 2 / len(xc)
    lam = lam_rel * ev.mean()
    return v @ np.diag((ev + lam) ** (-alpha)) @ v.T


def main():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    xt, yt = anc["X_text"].astype(np.float64), anc["Y_text"].astype(np.float64)
    data = {"Flickr-5k": (flk["X_audio"].astype(np.float64), flk["Y_image"].astype(np.float64)),
            "AVE": (ave["X_audio_full"].astype(np.float64), ave["Y_image_mean5"].astype(np.float64))}
    xc, yc = xt - xt.mean(0, keepdims=True), yt - yt.mean(0, keepdims=True)

    configs = [(0.0, None)] + [(a, l) for a in ALPHAS for l in LAMS]
    fitted = {}
    for alpha, lam in configs:
        wx = np.eye(512) if alpha == 0 else whitener(xc, alpha, lam)
        wy = np.eye(512) if alpha == 0 else whitener(yc, alpha, lam)
        xw, yw = xc @ wx, yc @ wy
        _, vx = pcs(xw); _, vy = pcs(yw)
        for k in (KA, KI, 512):
            fitted[(alpha, lam, k)] = (wx, wy, vx[:, :k], vy[:, :k], procrustes(xw @ vx[:, :k], yw @ vy[:, :k]))

    rows = []
    for ds, (xa, yi) in data.items():
        a, i = xa - xa.mean(0, keepdims=True), yi - yi.mean(0, keepdims=True)
        refs = {}
        for alpha, lam in configs:
            for ktag, ka, ki in (("selected", KA, KI), ("k512", 512, 512)):
                row = {"dataset": ds, "k": ktag, "alpha": alpha, "lam_rel": lam}
                for d, k in (("a2i", ka), ("i2a", ki)):
                    wx, wy, vxk, vyk, w = fitted[(alpha, lam, k)]
                    r = rank_metrics((a @ wx) @ vxk @ w, (i @ wy) @ vyk)
                    if alpha == 0:
                        refs[(ktag, d)] = r
                    ref = refs[(ktag, d)]
                    row.update({f"{d}_r1": r[f"r1_{d}"], f"{d}_r5": r[f"r5_{d}"], f"{d}_map": r[f"map_{d}"],
                                f"{d}_d": r[f"map_{d}"] - ref[f"map_{d}"],
                                f"{d}_p": 1.0 if alpha == 0 else perm_p(ref[f"rr_{d}"], r[f"rr_{d}"]),
                                f"{d}_skew": r[f"skew_{d}"]})
                rows.append(row)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "final_softwhiten.csv", index=False)
    cols = ["dataset", "k", "alpha", "lam_rel", "a2i_map", "a2i_d", "a2i_p", "i2a_map", "i2a_d", "i2a_p"]
    print(df[cols].round(3).to_string())


if __name__ == "__main__":
    main()
