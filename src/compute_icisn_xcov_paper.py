"""ICISN 2027: every number of the Experiments section for the final method = centering + xcov-k (top-k singular
pairs of the centered-anchor cross-covariance, i.e. rank-k truncated Procrustes), cosine scoring.

k per direction = argmax of the mean benchmark mAP over {128, 192, 256, 512} (both directions select 128).
Outputs outputs/paper_metrics/icisn2027/xcovpaper_*.csv|json.   Run: py -m src.compute_icisn_xcov_paper
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.compute_icisn_final import EMB, OUT, boot_std, l2n, pcs, perm_p, procrustes, rank_metrics

KGRID = [16, 32, 64, 128, 192, 256, 512]
anc = np.load(EMB / "anchor_embeddings.npz"); flk = np.load(EMB / "flickr_embeddings.npz"); ave = np.load(EMB / "ave_embeddings.npz")
xt, yt = anc["X_text"].astype(float), anc["Y_text"].astype(float)
mx, my = xt.mean(0, keepdims=True), yt.mean(0, keepdims=True)
xc, yc = xt - mx, yt - my
_, vx = pcs(xc); _, vy = pcs(yc)
uc, sc, vtc = np.linalg.svd(xc.T @ yc); vc = vtc.T
uu, _, vtu = np.linalg.svd(xt.T @ yt); vu = vtu.T          # uncentered cross-covariance (ablation)
w_unc = procrustes(xt, yt)
data = {"Flickr-5k": (flk["X_audio"].astype(float), flk["Y_image"].astype(float)),
        "AVE": (ave["X_audio_full"].astype(float), ave["Y_image_mean5"].astype(float))}
cen = lambda a, b: (a - a.mean(0, keepdims=True), b - b.mean(0, keepdims=True))


def f_xcov(k):  # centered inputs
    return lambda a, i: (a @ uc[:, :k], i @ vc[:, :k])


def f_pca(k):
    w = procrustes(xc @ vx[:, :k], yc @ vy[:, :k])
    return lambda a, i: (a @ vx[:, :k] @ w, i @ vy[:, :k])


def f_naive():
    return lambda a, i: (a @ w_unc, i)


def f_xcov_unc(k):  # uncentered inputs
    return lambda a, i: (a @ uu[:, :k], i @ vu[:, :k])


def run(fn, a, i):
    return rank_metrics(*fn(a, i))


def main():
    summary = {}
    C = {ds: cen(*data[ds]) for ds in data}
    # ---- k sweep (xcov and PCA), selection ----
    rows = []
    for ds, (a, i) in C.items():
        for k in KGRID:
            for m, f in (("xcov", f_xcov), ("pca", f_pca)):
                r = run(f(k), a, i)
                rows.append(dict(dataset=ds, method=m, k=k, a2i_map=r["map_a2i"], a2i_bstd=boot_std(r["rr_a2i"]), a2i_r1=r["r1_a2i"], a2i_r5=r["r5_a2i"],
                                 a2i_skew=r["skew_a2i"], i2a_map=r["map_i2a"], i2a_bstd=boot_std(r["rr_i2a"]), i2a_r1=r["r1_i2a"], i2a_r5=r["r5_i2a"], i2a_skew=r["skew_i2a"]))
    sw = pd.DataFrame(rows); sw.round(4).to_csv(OUT / "xcovpaper_ksweep.csv", index=False)
    # k = 128 for both directions: argmax of the mean benchmark mAP over {128, 192, 256, 512} (chosen on the audio-image
    # benchmarks, as in the paper); the anchor-only selection is a separate analysis (compute_icisn_xcov_ksel_anchor).
    four = sw[(sw.method == "xcov") & sw.k.isin([128, 192, 256, 512])].groupby("k")[["a2i_map", "i2a_map"]].mean()
    ka, ki = int(four.a2i_map.idxmax()), int(four.i2a_map.idxmax())
    assert (ka, ki) == (128, 128), (ka, ki)
    summary.update(k_a2i=ka, k_i2a=ki, mean_map_by_k={c: {str(k): float(v) for k, v in four[c].items()} for c in four})
    print("selected k (mean benchmark mAP over 128/192/256/512):", ka, ki)
    print(sw.pivot_table(index="k", columns=["dataset", "method"], values=["a2i_map", "i2a_map"]).round(3).to_string())

    # ---- main results + ablation rows ----
    specs = {"naive": (f_naive(), f_naive(), False), "xcov_only": (f_xcov_unc(ka), f_xcov_unc(ki), False),
             "center_only": (f_xcov(512), f_xcov(512), True), "center_pca": (f_pca(ka), f_pca(ki), True),
             "ours": (f_xcov(ka), f_xcov(ki), True)}
    res, rr = [], {}
    for ds, (a0, i0) in data.items():
        for name, (fa, fi, centered) in specs.items():
            a, i = C[ds] if centered else (a0, i0)
            ra, ri = run(fa, a, i), run(fi, a, i)
            rr[(ds, name)] = (ra, ri)
    for ds in data:
        ours = rr[(ds, "ours")]
        for name in specs:
            ra, ri = rr[(ds, name)]
            res.append(dict(dataset=ds, method=name, a2i_r1=ra["r1_a2i"], a2i_r5=ra["r5_a2i"], a2i_map=ra["map_a2i"], a2i_bstd=boot_std(ra["rr_a2i"]),
                            a2i_skew=ra["skew_a2i"], i2a_r1=ri["r1_i2a"], i2a_r5=ri["r5_i2a"], i2a_map=ri["map_i2a"], i2a_bstd=boot_std(ri["rr_i2a"]),
                            i2a_skew=ri["skew_i2a"],
                            d_a2i_vs_ours=ra["map_a2i"] - ours[0]["map_a2i"], p_a2i_vs_ours=perm_p(ours[0]["rr_a2i"], ra["rr_a2i"]) if name != "ours" else 1.0,
                            d_i2a_vs_ours=ri["map_i2a"] - ours[1]["map_i2a"], p_i2a_vs_ours=perm_p(ours[1]["rr_i2a"], ri["rr_i2a"]) if name != "ours" else 1.0))
    rdf = pd.DataFrame(res); rdf.round(4).to_csv(OUT / "xcovpaper_main_ablation.csv", index=False)
    print(rdf.round(3).to_string())

    # share of the gain over Naive OP that centering alone provides
    share = {}
    for ds in data:
        for d in ("a2i", "i2a"):
            n, c, o = (rdf[(rdf.dataset == ds) & (rdf.method == m)][f"{d}_map"].iloc[0] for m in ("naive", "center_only", "ours"))
            share[f"{ds}_{d}"] = (c - n) / (o - n)
    summary["centering_share_of_gain"] = share

    # ---- inductive calibration (Flickr, 1000 pool / 4000 test, 5 seeds) ----
    xa, yi = data["Flickr-5k"]
    cal = []
    for seed in (42, 123, 2026, 7, 99):
        p = np.random.default_rng(seed).permutation(len(xa)); pool, te = p[:1000], p[1000:]
        a_te, i_te = xa[te], yi[te]
        def evalc(mu_a, mu_i):
            return run(f_xcov(ka), a_te - mu_a, i_te - mu_i)["map_a2i"], run(f_xcov(ki), a_te - mu_a, i_te - mu_i)["map_i2a"]
        a, b = evalc(a_te.mean(0, keepdims=True), i_te.mean(0, keepdims=True))
        cal.append(dict(seed=seed, regime="oracle", n_cal=4000, map_a2i=a, map_i2a=b))
        r = run(f_naive(), a_te, i_te)
        cal.append(dict(seed=seed, regime="uncentered", n_cal=0, map_a2i=r["map_a2i"], map_i2a=r["map_i2a"]))
        for n in (10, 25, 50, 100, 250, 500, 1000):
            sub = pool[:n]; mu_a, mu_i = xa[sub].mean(0, keepdims=True), yi[sub].mean(0, keepdims=True)
            a, b = evalc(mu_a, mu_i)
            cal.append(dict(seed=seed, regime="inductive", n_cal=n, map_a2i=a, map_i2a=b,
                            mu_err_audio=float(np.linalg.norm(mu_a[0] - a_te.mean(0))), mu_err_image=float(np.linalg.norm(mu_i[0] - i_te.mean(0)))))
    cal = pd.DataFrame(cal)
    cs = cal.groupby(["regime", "n_cal"]).agg(map_a2i=("map_a2i", "mean"), map_a2i_std=("map_a2i", "std"), map_i2a=("map_i2a", "mean"),
                                             map_i2a_std=("map_i2a", "std"), mu_err_audio=("mu_err_audio", "mean"), mu_err_image=("mu_err_image", "mean")).reset_index()
    cs.round(4).to_csv(OUT / "xcovpaper_calibration_summary.csv", index=False)
    print(cs.round(3).to_string())

    # ---- cross-covariance spectrum ----
    e = sc ** 2; cum = np.cumsum(e) / e.sum()
    pd.DataFrame({"k": np.arange(1, 513), "sigma": sc, "cum_energy": cum}).to_csv(OUT / "xcovpaper_spectrum.csv", index=False)
    summary["xcov_spectrum"] = {"pr": float(e.sum() ** 2 / (e ** 2).sum()), "cum_energy": {str(k): float(cum[k - 1]) for k in (16, 64, 128, 192, 256, 384)},
                                "k_for_90": int(np.searchsorted(cum, 0.90) + 1), "k_for_99": int(np.searchsorted(cum, 0.99) + 1)}

    # ---- xcov vs PCA vs centering-only: same-k and selected-k comparisons (permutation p, mAP) ----
    cmp = []
    for ds in data:
        a, i = C[ds]
        for d, kk in (("a2i", ka), ("i2a", ki)):
            rx, rp = run(f_xcov(kk), a, i), run(f_pca(kk), a, i)
            r512 = run(f_xcov(512), a, i)
            cmp.append(dict(dataset=ds, direction=d, k=kk, xcov=rx[f"map_{d}"], pca_samek=rp[f"map_{d}"], d_vs_pca_samek=rx[f"map_{d}"] - rp[f"map_{d}"],
                            p_vs_pca_samek=perm_p(rp[f"rr_{d}"], rx[f"rr_{d}"]), center_only=r512[f"map_{d}"], d_vs_center_only=rx[f"map_{d}"] - r512[f"map_{d}"],
                            p_vs_center_only=perm_p(r512[f"rr_{d}"], rx[f"rr_{d}"]),
                            skew_xcov=rx[f"skew_{d}"], skew_center_only=r512[f"skew_{d}"]))
        # PCA at its own best k (128 A2I / 192 I2A)
        for d, kk in (("a2i", 128), ("i2a", 192)):
            rx, rp = run(f_xcov(ka if d == "a2i" else ki), a, i), run(f_pca(kk), a, i)
            cmp[-1 if d == "i2a" else -2].update(pca_bestk=rp[f"map_{d}"], p_vs_pca_bestk=perm_p(rp[f"rr_{d}"], rx[f"rr_{d}"]))
    cdf = pd.DataFrame(cmp); cdf.round(4).to_csv(OUT / "xcovpaper_comparisons.csv", index=False)
    print(cdf.round(3).to_string())

    # ---- qualitative: top-4 under the final model for the three queries ----
    meta = pd.read_csv(EMB / "flickr_pairs_meta.csv", dtype=str)
    ids = meta["pair_id"].tolist()
    a, i = C["Flickr-5k"]
    q, g = f_xcov(ka)(a, i)
    sim = l2n(q) @ l2n(g).T
    qual = {}
    for qid in ("3997471425", "3768890249", "11251040813"):
        j = ids.index(qid)
        order = np.argsort(-sim[j])
        qual[qid] = {"rank_of_paired": int(np.sum(sim[j] > sim[j, j]) + 1), "top4_ids": [ids[t] for t in order[:4]]}
    summary["qualitative"] = qual
    print(json.dumps(qual, indent=1))
    (OUT / "xcovpaper_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
