"""ICISN 2027: fine k sweep for xcov-k (and PCA-k for reference), centering + cosine.
Run: py -m src.compute_icisn_xcov_ksweep -> outputs/paper_metrics/icisn2027/final_xcov_ksweep.csv
"""
import numpy as np, pandas as pd
from src.compute_icisn_final import EMB, OUT, pcs, procrustes, rank_metrics

KS = [16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512]
anc = np.load(EMB / "anchor_embeddings.npz"); flk = np.load(EMB / "flickr_embeddings.npz"); ave = np.load(EMB / "ave_embeddings.npz")
meta = pd.read_csv(EMB / "ave_meta.csv"); split = meta["split"].to_numpy()
xt, yt = anc["X_text"].astype(float), anc["Y_text"].astype(float)
xc, yc = xt - xt.mean(0, keepdims=True), yt - yt.mean(0, keepdims=True)
_, vx = pcs(xc); _, vy = pcs(yc)
uc, _, vt = np.linalg.svd(xc.T @ yc); vc = vt.T
cen = lambda a, b: (a - a.mean(0, keepdims=True), b - b.mean(0, keepdims=True))
xa_a, yi_a = ave["X_audio_full"].astype(float), ave["Y_image_mean5"].astype(float)
D = {"Flickr-5k": cen(flk["X_audio"].astype(float), flk["Y_image"].astype(float)), "AVE": cen(xa_a, yi_a),
     "AVE-train": cen(xa_a[split == "train"], yi_a[split == "train"]), "AVE-val": cen(xa_a[split == "val"], yi_a[split == "val"]),
     "AVE-test": cen(xa_a[split == "test"], yi_a[split == "test"])}
rows = []
for k in KS:
    w = procrustes(xc @ vx[:, :k], yc @ vy[:, :k])
    fn = {"pca": lambda a, i: (a @ vx[:, :k] @ w, i @ vy[:, :k]), "xcov": lambda a, i: (a @ uc[:, :k], i @ vc[:, :k])}
    for ds, (a, i) in D.items():
        for m, f in fn.items():
            r = rank_metrics(*f(a, i))
            rows.append(dict(dataset=ds, method=m, k=k, a2i_map=r["map_a2i"], i2a_map=r["map_i2a"], a2i_r10=None, skew_a2i=r["skew_a2i"], skew_i2a=r["skew_i2a"]))
df = pd.DataFrame(rows).drop(columns="a2i_r10"); df.round(4).to_csv(OUT / "final_xcov_ksweep.csv", index=False)
for d in ("a2i", "i2a"):
    print(d.upper(), "mAP"); print(df.pivot_table(index="k", columns=["dataset", "method"], values=f"{d}_map").round(3)[[("Flickr-5k", "xcov"), ("Flickr-5k", "pca"), ("AVE", "xcov"), ("AVE", "pca"), ("AVE-train", "xcov"), ("AVE-val", "xcov"), ("AVE-test", "xcov")]].to_string())
