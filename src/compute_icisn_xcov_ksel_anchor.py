"""ICISN 2027: choose k for xcov-k and PCA-k using text anchors only (no audio/image of any benchmark).

5-fold CV over the 10,192 anchors: fit centering + (cross-covariance SVD | PCA+Procrustes) on 4/5, then retrieve the
paired CLIP-text embedding from the CLAP-text embedding (and the reverse) on the held-out 1/5. For each method and
direction, k = argmax of the mean held-out MRR. Run: py -m src.compute_icisn_xcov_ksel_anchor
Writes outputs/paper_metrics/icisn2027/xcovpaper_ksel_anchor.csv and xcovpaper_ksel.json
"""
import json
import numpy as np, pandas as pd
from src.compute_icisn_final import EMB, OUT, l2n, procrustes

KGRID = [8, 16, 21, 32, 48, 64, 96, 128, 192, 256, 384, 512]
anc = np.load(EMB / "anchor_embeddings.npz")
xt, yt = anc["X_text"].astype(float), anc["Y_text"].astype(float)
folds = np.array_split(np.random.default_rng(0).permutation(len(xt)), 5)


def mrr(qe, ge):
    m = l2n(qe) @ l2n(ge).T
    d = np.diag(m)
    return (np.mean(1 / (np.sum(m > d[:, None], axis=1) + 1)) * 100, np.mean(1 / (np.sum(m.T > d[:, None], axis=1) + 1)) * 100)


rows = []
for f in range(5):
    te = folds[f]; tr = np.concatenate([folds[g] for g in range(5) if g != f])
    mx, my = xt[tr].mean(0, keepdims=True), yt[tr].mean(0, keepdims=True)
    xc, yc = xt[tr] - mx, yt[tr] - my
    u, _, vt = np.linalg.svd(xc.T @ yc); v = vt.T
    _, _, vxt = np.linalg.svd(xc, full_matrices=False); _, _, vyt = np.linalg.svd(yc, full_matrices=False)
    vx, vy = vxt.T, vyt.T
    a, b = xt[te] - mx, yt[te] - my
    for k in KGRID:
        x2y, y2x = mrr(a @ u[:, :k], b @ v[:, :k])
        w = procrustes(xc @ vx[:, :k], yc @ vy[:, :k])
        px2y, py2x = mrr(a @ vx[:, :k] @ w, b @ vy[:, :k])
        rows.append(dict(fold=f, k=k, xcov_x2y=x2y, xcov_y2x=y2x, pca_x2y=px2y, pca_y2x=py2x))
df = pd.DataFrame(rows)
g = df.groupby("k").agg(**{c: (c, "mean") for c in ("xcov_x2y", "xcov_y2x", "pca_x2y", "pca_y2x")},
                        **{c + "_sd": (c, "std") for c in ("xcov_x2y", "xcov_y2x", "pca_x2y", "pca_y2x")}).reset_index()
g.round(3).to_csv(OUT / "xcovpaper_ksel_anchor.csv", index=False)
print(g.round(2).to_string(index=False))
sel = {"xcov": {"a2i": int(g.loc[g.xcov_x2y.idxmax(), "k"]), "i2a": int(g.loc[g.xcov_y2x.idxmax(), "k"])},
       "pca": {"a2i": int(g.loc[g.pca_x2y.idxmax(), "k"]), "i2a": int(g.loc[g.pca_y2x.idxmax(), "k"])}}
(OUT / "xcovpaper_ksel.json").write_text(json.dumps(sel))
print(sel)
