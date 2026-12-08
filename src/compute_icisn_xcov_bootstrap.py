"""ICISN 2027: bootstrap CIs for all metrics (R@1, R@5, R@10, mAP) of xcov-k and PCA-k, plus paired xcov - PCA.

Both methods: centering (transductive, own-set means), cosine. k per direction = best by mean mAP over both
benchmarks (PCA: 128/192, xcov: 128/128). 10,000 bootstrap resamples over queries.
Run: py -m src.compute_icisn_xcov_bootstrap -> outputs/paper_metrics/icisn2027/final_xcov_bootstrap.csv
"""
import numpy as np, pandas as pd
from src.compute_icisn_final import EMB, OUT, pcs, procrustes
from src.compute_icisn_xcov_test import ranks

NB = 10000
anc = np.load(EMB / "anchor_embeddings.npz"); flk = np.load(EMB / "flickr_embeddings.npz"); ave = np.load(EMB / "ave_embeddings.npz")
xt, yt = anc["X_text"].astype(float), anc["Y_text"].astype(float)
xc, yc = xt - xt.mean(0, keepdims=True), yt - yt.mean(0, keepdims=True)
_, vx = pcs(xc); _, vy = pcs(yc)
uc, _, vt = np.linalg.svd(xc.T @ yc); vc = vt.T


def pca(k):
    w = procrustes(xc @ vx[:, :k], yc @ vy[:, :k])
    return lambda a, i: (a @ vx[:, :k] @ w, i @ vy[:, :k])


def xcv(k):
    return lambda a, i: (a @ uc[:, :k], i @ vc[:, :k])


cen = lambda a, b: (a - a.mean(0, keepdims=True), b - b.mean(0, keepdims=True))
D = {"Flickr-5k": cen(flk["X_audio"].astype(float), flk["Y_image"].astype(float)),
     "AVE": cen(ave["X_audio_full"].astype(float), ave["Y_image_mean5"].astype(float))}
K = {"pca": {"a2i": 128, "i2a": 192}, "xcov": {"a2i": 128, "i2a": 128}}
F = {"pca": pca, "xcov": xcv}
MET = {"R@1": lambda r: (r <= 1) * 100.0, "R@5": lambda r: (r <= 5) * 100.0,
       "R@10": lambda r: (r <= 10) * 100.0, "mAP": lambda r: 100.0 / r}
rows = []
for ds, (a, i) in D.items():
    for d, ix in (("a2i", 0), ("i2a", 1)):
        per = {m: {} for m in F}
        for m in F:
            rk = ranks(*F[m](K[m][d])(a, i))[ix]
            per[m] = {name: fn(rk) for name, fn in MET.items()}
        n = len(per["pca"]["mAP"])
        rng = np.random.default_rng(0)
        idx = np.concatenate([rng.integers(0, n, size=(1000, n)) for _ in range(NB // 1000)])
        for name in MET:
            bx, bp = per["xcov"][name][idx].mean(1), per["pca"][name][idx].mean(1)
            diff = bx - bp
            rows.append(dict(dataset=ds, direction=d, metric=name, k_pca=K["pca"][d], k_xcov=K["xcov"][d],
                             pca=per["pca"][name].mean(), pca_lo=np.percentile(bp, 2.5), pca_hi=np.percentile(bp, 97.5),
                             xcov=per["xcov"][name].mean(), xcov_std=bx.std(), xcov_lo=np.percentile(bx, 2.5), xcov_hi=np.percentile(bx, 97.5),
                             d=(per["xcov"][name] - per["pca"][name]).mean(), d_lo=np.percentile(diff, 2.5), d_hi=np.percentile(diff, 97.5),
                             p_two=min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))))
df = pd.DataFrame(rows)
df.round(4).to_csv(OUT / "final_xcov_bootstrap.csv", index=False)
print(df[["dataset", "direction", "metric", "xcov", "xcov_std", "xcov_lo", "xcov_hi", "pca", "d", "d_lo", "d_hi", "p_two"]].round(3).to_string(index=False))
