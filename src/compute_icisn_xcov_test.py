"""ICISN 2027: cross-covariance top-k (xcov) vs PCA-k, paired tests.

Both: centering + cosine. PCA-k = PCA on centered anchors + Procrustes. xcov-k = top-k singular pairs of the
centered-anchor cross-covariance X^T Y, both modalities projected on their k singular vectors.
(1) every k in {128,192,256,512} on Flickr-5k and AVE: mAP (sign-flip permutation, Holm over the k<512 tests),
    R@1 / R@5 (paired bootstrap 95% CI, 10,000 resamples). k=512 is identical by construction.
(2) held-out k: choose k per method and direction on AVE-train, report AVE-test and Flickr-5k.
Run: py -m src.compute_icisn_xcov_test  ->  final_xcov_test.csv, final_xcov_heldout.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.compute_icisn_final import EMB, KS, OUT, l2n, pcs, perm_p, procrustes, rank_metrics

NB = 10000


def ranks(a, b):
    m = l2n(a) @ l2n(b).T
    d = np.diag(m)
    return np.sum(m > d[:, None], axis=1) + 1, np.sum(m.T > d[:, None], axis=1) + 1


def boot_ci(h1, h2, seed=0):
    diff = h1.astype(float) - h2.astype(float)
    rng = np.random.default_rng(seed)
    n = len(diff)
    m = np.concatenate([diff[rng.integers(0, n, size=(1000, n))].mean(1) for _ in range(NB // 1000)])
    lo, hi = np.percentile(m, [2.5, 97.5]) * 100
    return diff.mean() * 100, lo, hi


def main():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    meta = pd.read_csv(EMB / "ave_meta.csv")
    xt, yt = anc["X_text"].astype(np.float64), anc["Y_text"].astype(np.float64)
    xa_a, yi_a = ave["X_audio_full"].astype(np.float64), ave["Y_image_mean5"].astype(np.float64)
    split = meta["split"].to_numpy()
    xc, yc = xt - xt.mean(0, keepdims=True), yt - yt.mean(0, keepdims=True)
    _, vx = pcs(xc); _, vy = pcs(yc)
    uc, _, vtc = np.linalg.svd(xc.T @ yc); vc = vtc.T

    def pca_proj(k):
        w = procrustes(xc @ vx[:, :k], yc @ vy[:, :k])
        return lambda a, i: (a @ vx[:, :k] @ w, i @ vy[:, :k])

    def xcov_proj(k):
        return lambda a, i: (a @ uc[:, :k], i @ vc[:, :k])

    pcaf = {k: pca_proj(k) for k in KS}
    xcf = {k: xcov_proj(k) for k in KS}

    def cen(xa, yi):
        return xa - xa.mean(0, keepdims=True), yi - yi.mean(0, keepdims=True)

    sets = {"Flickr-5k": cen(flk["X_audio"].astype(np.float64), flk["Y_image"].astype(np.float64)),
            "AVE": cen(xa_a, yi_a)}
    rows = []
    for ds, (a, i) in sets.items():
        for k in KS:
            rp, rx = rank_metrics(*pcaf[k](a, i)), rank_metrics(*xcf[k](a, i))
            kp, kx = ranks(*pcaf[k](a, i)), ranks(*xcf[k](a, i))
            for d, ix in (("a2i", 0), ("i2a", 1)):
                row = {"dataset": ds, "k": k, "direction": d,
                       "pca_map": rp[f"map_{d}"], "xcov_map": rx[f"map_{d}"],
                       "d_map": rx[f"map_{d}"] - rp[f"map_{d}"],
                       "p_map": 1.0 if k == 512 else perm_p(rp[f"rr_{d}"], rx[f"rr_{d}"])}
                for met, thr in (("r1", 1), ("r5", 5)):
                    dm, lo, hi = boot_ci(kx[ix] <= thr, kp[ix] <= thr)
                    row.update({f"pca_{met}": rp[f"{met}_{d}"], f"xcov_{met}": rx[f"{met}_{d}"],
                                f"d_{met}": dm, f"{met}_lo": lo, f"{met}_hi": hi})
                rows.append(row)
    df = pd.DataFrame(rows)
    # Holm correction over the mAP tests with k < 512 (12 tests)
    m = df.k < 512
    p = df.loc[m, "p_map"].to_numpy(); order = np.argsort(p); adj = np.empty_like(p)
    run = 0.0
    for r, idx in enumerate(order):
        run = max(run, (len(p) - r) * p[idx]); adj[idx] = min(run, 1.0)
    df["p_holm"] = np.nan
    df.loc[m, "p_holm"] = adj
    df.round(4).to_csv(OUT / "final_xcov_test.csv", index=False)
    print(df[["dataset", "k", "direction", "pca_map", "xcov_map", "d_map", "p_map", "p_holm",
              "d_r1", "r1_lo", "r1_hi", "d_r5", "r5_lo", "r5_hi"]].round(3).to_string())

    # ---- held-out k selection on AVE-train ----
    rows = []
    tr = cen(xa_a[split == "train"], yi_a[split == "train"])
    te = cen(xa_a[split == "test"], yi_a[split == "test"])
    sel = {}
    for name, fs in (("pca", pcaf), ("xcov", xcf)):
        for d in ("a2i", "i2a"):
            sc = {k: rank_metrics(*fs[k](*tr))[f"map_{d}"] for k in KS}
            sel[(name, d)] = max(sc, key=sc.get)
    for tag, (a, i) in {"AVE-test": te, "Flickr-5k": sets["Flickr-5k"]}.items():
        res = {}
        for name, fs in (("pca", pcaf), ("xcov", xcf)):
            for d in ("a2i", "i2a"):
                res[(name, d)] = rank_metrics(*fs[sel[(name, d)]](a, i))
        for d in ("a2i", "i2a"):
            rp, rx = res[("pca", d)], res[("xcov", d)]
            rows.append({"eval": tag, "direction": d, "k_pca": sel[("pca", d)], "k_xcov": sel[("xcov", d)],
                         "pca_map": rp[f"map_{d}"], "xcov_map": rx[f"map_{d}"], "d_map": rx[f"map_{d}"] - rp[f"map_{d}"],
                         "p_map": perm_p(rp[f"rr_{d}"], rx[f"rr_{d}"]),
                         "pca_r1": rp[f"r1_{d}"], "xcov_r1": rx[f"r1_{d}"], "pca_r5": rp[f"r5_{d}"], "xcov_r5": rx[f"r5_{d}"]})
    ho = pd.DataFrame(rows)
    ho.round(4).to_csv(OUT / "final_xcov_heldout.csv", index=False)
    print(ho.round(3).to_string())


if __name__ == "__main__":
    main()
