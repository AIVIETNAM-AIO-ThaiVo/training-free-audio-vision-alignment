"""ICISN 2027: does per-dimension standardization (after centering) help?

Variants (all: centering + PCA-k + Procrustes + cosine, same k as the final setting):
  full        centering only (current method)
  std_anchor  centered inputs divided by per-dimension std of the text anchors (fit-time statistic)
  std_test    centered inputs divided by per-dimension std of the evaluation set (transductive, like centering)
Run from project root:  py -m src.compute_icisn_standardize
Writes outputs/paper_metrics/icisn2027/final_standardize.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.compute_icisn_final import EMB, KS, OUT, pcs, perm_p, procrustes, rank_metrics

KA, KI = 128, 192
EPS = 1e-8


def fit(xt, yt, k, sx, sy):
    mx, my = xt.mean(0, keepdims=True), yt.mean(0, keepdims=True)
    xc, yc = (xt - mx) / sx, (yt - my) / sy
    _, vx = pcs(xc); _, vy = pcs(yc)
    vx, vy = vx[:, :k], vy[:, :k]
    return vx, vy, procrustes(xc @ vx, yc @ vy)


def main():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    xt, yt = anc["X_text"].astype(np.float64), anc["Y_text"].astype(np.float64)
    data = {"Flickr-5k": (flk["X_audio"].astype(np.float64), flk["Y_image"].astype(np.float64)),
            "AVE": (ave["X_audio_full"].astype(np.float64), ave["Y_image_mean5"].astype(np.float64))}
    sxa, sya = xt.std(0, keepdims=True) + EPS, yt.std(0, keepdims=True) + EPS
    ones_x, ones_y = np.ones_like(sxa), np.ones_like(sya)
    maps = {}
    for k in sorted({KA, KI, 512}):
        maps[("full", k)] = fit(xt, yt, k, ones_x, ones_y)
        maps[("std_anchor", k)] = fit(xt, yt, k, sxa, sya)
        maps[("std_test", k)] = fit(xt, yt, k, sxa, sya)  # fit on anchors; test scaling differs at inference

    rows = []
    for ds, (xa, yi) in data.items():
        ma, mi = xa.mean(0, keepdims=True), yi.mean(0, keepdims=True)
        sta, sti = xa.std(0, keepdims=True) + EPS, yi.std(0, keepdims=True) + EPS
        for k_tag, k_a, k_i in (("selected", KA, KI), ("k512", 512, 512)):
            res = {}
            for var in ("full", "std_anchor", "std_test"):
                out = {}
                for d, k in (("a2i", k_a), ("i2a", k_i)):
                    vx, vy, w = maps[(var, k)]
                    sa, si = {"full": (1, 1), "std_anchor": (sxa, sya), "std_test": (sta, sti)}[var]
                    r = rank_metrics(((xa - ma) / sa) @ vx @ w, ((yi - mi) / si) @ vy)
                    out[d] = r
                res[var] = out
            for var, out in res.items():
                row = {"dataset": ds, "k": k_tag, "variant": var}
                for d in ("a2i", "i2a"):
                    r, ref = out[d], res["full"][d]
                    row.update({f"{d}_r1": r[f"r1_{d}"], f"{d}_r5": r[f"r5_{d}"], f"{d}_map": r[f"map_{d}"],
                                f"{d}_d_map": r[f"map_{d}"] - ref[f"map_{d}"],
                                f"{d}_p": perm_p(ref[f"rr_{d}"], r[f"rr_{d}"]),
                                f"{d}_skew": r[f"skew_{d}"]})
                rows.append(row)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "final_standardize.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
