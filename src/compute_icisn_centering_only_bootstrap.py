"""ICISN 2027: bootstrap CIs for the centering-only baseline (512-d Procrustes, no PCA, no xcov).
This equals xcov-512 (cosine-equivalent). Also paired differences of PCA-k and xcov-k vs this baseline.
Run: py -m src.compute_icisn_centering_only_bootstrap -> outputs/paper_metrics/icisn2027/final_centering_only_bootstrap.csv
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
w512 = procrustes(xc, yc)


def pca(k):
    w = procrustes(xc @ vx[:, :k], yc @ vy[:, :k])
    return lambda a, i: (a @ vx[:, :k] @ w, i @ vy[:, :k])


F = {"center_only": lambda k: (lambda a, i: (a @ w512, i)),
     "pca": pca, "xcov": lambda k: (lambda a, i: (a @ uc[:, :k], i @ vc[:, :k]))}
K = {"center_only": {"a2i": 512, "i2a": 512}, "pca": {"a2i": 128, "i2a": 192}, "xcov": {"a2i": 128, "i2a": 128}}
cen = lambda a, b: (a - a.mean(0, keepdims=True), b - b.mean(0, keepdims=True))
D = {"Flickr-5k": cen(flk["X_audio"].astype(float), flk["Y_image"].astype(float)),
     "AVE": cen(ave["X_audio_full"].astype(float), ave["Y_image_mean5"].astype(float))}
MET = {"R@1": lambda r: (r <= 1) * 100.0, "R@5": lambda r: (r <= 5) * 100.0, "R@10": lambda r: (r <= 10) * 100.0, "mAP": lambda r: 100.0 / r}
rows = []
for ds, (a, i) in D.items():
    for d, ix in (("a2i", 0), ("i2a", 1)):
        per = {m: {n: fn(ranks(*F[m](K[m][d])(a, i))[ix]) for n, fn in MET.items()} for m in F}
        n = len(per["center_only"]["mAP"]); rng = np.random.default_rng(0)
        idx = np.concatenate([rng.integers(0, n, size=(1000, n)) for _ in range(NB // 1000)])
        for name in MET:
            b0 = per["center_only"][name][idx].mean(1)
            row = dict(dataset=ds, direction=d, metric=name, center_only=per["center_only"][name].mean(), std=b0.std(),
                       lo=np.percentile(b0, 2.5), hi=np.percentile(b0, 97.5))
            for m in ("pca", "xcov"):
                diff = per[m][name][idx].mean(1) - b0
                row.update({f"{m}": per[m][name].mean(), f"{m}_d": (per[m][name] - per["center_only"][name]).mean(),
                            f"{m}_d_lo": np.percentile(diff, 2.5), f"{m}_d_hi": np.percentile(diff, 97.5),
                            f"{m}_p": min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))})
            rows.append(row)
df = pd.DataFrame(rows); df.round(4).to_csv(OUT / "final_centering_only_bootstrap.csv", index=False)
print(df.round(3).to_string(index=False))
