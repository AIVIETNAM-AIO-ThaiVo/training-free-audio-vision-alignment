"""ICISN 2027: Procrustes-compatible alternatives to PCA-k (all use centering + cosine).

  full        current method: PCA-k on centered anchors + Procrustes
  nopca       all 512 dims + Procrustes
  robust      iteratively reweighted Procrustes (weight = 1/residual, 10 iters), in PCA-k and in 512-d
  xcov        top-k singular pairs of the anchor cross-covariance X^T Y (PLS-style), rotation inside that subspace
  abtt_d      remove the top-d principal directions of each modality (All-but-the-Top), then Procrustes at 512-d
              and PCA-k; d in {1,2,3,5,10}

Run from project root:  py -m src.compute_icisn_variants
Writes outputs/paper_metrics/icisn2027/final_variants.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.compute_icisn_final import EMB, OUT, pcs, perm_p, procrustes, rank_metrics

KA, KI = 128, 192
DS = (1, 2, 3, 5, 10)


def robust_procrustes(x, y, iters=10):
    w = procrustes(x, y)
    for _ in range(iters):
        r = np.linalg.norm(x @ w - y, axis=1)
        wt = 1.0 / np.maximum(r, 1e-6)
        wt = np.sqrt(wt / wt.mean())[:, None]
        w = procrustes(x * wt, y * wt)
    return w


def main():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    xt, yt = anc["X_text"].astype(np.float64), anc["Y_text"].astype(np.float64)
    data = {"Flickr-5k": (flk["X_audio"].astype(np.float64), flk["Y_image"].astype(np.float64)),
            "AVE": (ave["X_audio_full"].astype(np.float64), ave["Y_image_mean5"].astype(np.float64))}
    xc, yc = xt - xt.mean(0, keepdims=True), yt - yt.mean(0, keepdims=True)
    _, vx = pcs(xc); _, vy = pcs(yc)
    uc, _, vtc = np.linalg.svd(xc.T @ yc)  # cross-covariance singular pairs
    vc = vtc.T

    # each model: callable (xa_centered, yi_centered, k) -> (a_proj, i_proj); k is the direction's k
    models = {}

    def pca_ols(vxk, vyk, w):
        return lambda a, i: (a @ vxk @ w, i @ vyk)

    cache = {}
    for k in (KA, KI, 512):
        vxk, vyk = vx[:, :k], vy[:, :k]
        cache[("full", k)] = pca_ols(vxk, vyk, procrustes(xc @ vxk, yc @ vyk))
        cache[("robust", k)] = pca_ols(vxk, vyk, robust_procrustes(xc @ vxk, yc @ vyk))
        cache[("xcov_proj", k)] = (lambda uk, vk: (lambda a, i: (a @ uk, i @ vk)))(uc[:, :k], vc[:, :k])
        cache[("xcov_map", k)] = (lambda uk, vk: (lambda a, i: (a @ uk @ vk.T, i)))(uc[:, :k], vc[:, :k])
        for d in DS:
            px, py = vx[:, d:], vy[:, d:]  # drop the top-d directions
            ax, ay = xc @ px, yc @ py
            kk = min(k, ax.shape[1])
            _, wx = pcs(ax); _, wy = pcs(ay)
            wxk, wyk = wx[:, :kk], wy[:, :kk]
            w = procrustes(ax @ wxk, ay @ wyk)
            cache[(f"abtt_{d}", k)] = (lambda px, py, wxk, wyk, w: (lambda a, i: (a @ px @ wxk @ w, i @ py @ wyk)))(px, py, wxk, wyk, w)

    variants = sorted({v for v, _ in cache}, key=lambda s: (s != "full", s))
    rows = []
    for ds, (xa, yi) in data.items():
        a, i = xa - xa.mean(0, keepdims=True), yi - yi.mean(0, keepdims=True)
        ref = {}
        for var in variants:
            for ktag in ("selected", "k512"):
                ka, ki = (KA, KI) if ktag == "selected" else (512, 512)
                ra = rank_metrics(*cache[(var, ka)](a, i))
                ri = rank_metrics(*cache[(var, ki)](a, i))
                row = {"dataset": ds, "k": ktag, "variant": var,
                       "a2i_r1": ra["r1_a2i"], "a2i_r5": ra["r5_a2i"], "a2i_map": ra["map_a2i"], "a2i_skew": ra["skew_a2i"],
                       "i2a_r1": ri["r1_i2a"], "i2a_r5": ri["r5_i2a"], "i2a_map": ri["map_i2a"], "i2a_skew": ri["skew_i2a"]}
                if var == "full":
                    ref[ktag] = (ra["rr_a2i"], ri["rr_i2a"], ra["map_a2i"], ri["map_i2a"])
                    row.update(a2i_d=0.0, a2i_p=1.0, i2a_d=0.0, i2a_p=1.0)
                else:
                    row.update(a2i_d=ra["map_a2i"] - ref[ktag][2], a2i_p=perm_p(ref[ktag][0], ra["rr_a2i"]),
                               i2a_d=ri["map_i2a"] - ref[ktag][3], i2a_p=perm_p(ref[ktag][1], ri["rr_i2a"]))
                rows.append(row)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "final_variants.csv", index=False)
    cols = ["dataset", "k", "variant", "a2i_r1", "a2i_r5", "a2i_map", "a2i_d", "a2i_p", "i2a_r1", "i2a_r5", "i2a_map", "i2a_d", "i2a_p"]
    print(df[cols].round(3).to_string())


if __name__ == "__main__":
    main()
