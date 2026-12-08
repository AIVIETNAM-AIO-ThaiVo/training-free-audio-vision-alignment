"""ICISN 2027: domain-reweighted Procrustes (importance weighting of text anchors).

w_i = softmax_i( max_j cos(x_t,i , x_a,j^cal) / tau ), cal = unlabeled audio of the evaluation set (transductive,
same regime as Table 1). Fit OP( X~^T diag(w) Y~ ) inside the PCA-k subspace (PCA itself unchanged).
tau -> inf recovers the unweighted baseline. Run: py -m src.compute_icisn_reweight
Writes outputs/paper_metrics/icisn2027/final_reweight.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.compute_icisn_final import EMB, OUT, l2n, pcs, perm_p, procrustes, rank_metrics

KA, KI = 128, 192
TAUS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.5)


def wprocrustes(x, y, w):
    u, _, vt = np.linalg.svd(x.T @ (w[:, None] * y), full_matrices=False)
    return u @ vt


def main():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    xt, yt = anc["X_text"].astype(np.float64), anc["Y_text"].astype(np.float64)
    data = {"Flickr-5k": (flk["X_audio"].astype(np.float64), flk["Y_image"].astype(np.float64)),
            "AVE": (ave["X_audio_full"].astype(np.float64), ave["Y_image_mean5"].astype(np.float64))}
    xc, yc = xt - xt.mean(0, keepdims=True), yt - yt.mean(0, keepdims=True)
    _, vx = pcs(xc); _, vy = pcs(yc)
    n = len(xc)

    rows = []
    for ds, (xa, yi) in data.items():
        a, i = xa - xa.mean(0, keepdims=True), yi - yi.mean(0, keepdims=True)
        s = np.max(l2n(xc) @ l2n(a).T, axis=1)  # closeness of each anchor to the calibration audio
        refs = {}
        for tau in (None,) + TAUS:
            if tau is None:
                w = np.full(n, 1.0 / n)
            else:
                z = s / tau
                w = np.exp(z - z.max()); w /= w.sum()
            ess = 1.0 / np.sum(w ** 2)
            for ktag, ka, ki in (("selected", KA, KI), ("k512", 512, 512)):
                res = {}
                for d, k in (("a2i", ka), ("i2a", ki)):
                    vxk, vyk = vx[:, :k], vy[:, :k]
                    wm = wprocrustes(xc @ vxk, yc @ vyk, w)
                    res[d] = rank_metrics(a @ vxk @ wm, i @ vyk)
                row = {"dataset": ds, "k": ktag, "tau": "uniform" if tau is None else tau, "ess": ess}
                for d in ("a2i", "i2a"):
                    r = res[d]
                    row.update({f"{d}_r1": r[f"r1_{d}"], f"{d}_r5": r[f"r5_{d}"], f"{d}_map": r[f"map_{d}"],
                                f"{d}_skew": r[f"skew_{d}"]})
                    if tau is None:
                        refs[(ktag, d)] = r
                    ref = refs[(ktag, d)]
                    row[f"{d}_d"] = r[f"map_{d}"] - ref[f"map_{d}"]
                    row[f"{d}_p"] = 1.0 if tau is None else perm_p(ref[f"rr_{d}"], r[f"rr_{d}"])
                rows.append(row)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "final_reweight.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
