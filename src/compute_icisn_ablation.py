"""ICISN 2027: held-out k selection + one-factor ablation (cosine scoring).

Run from project root:  py -m src.compute_icisn_ablation
Writes outputs/paper_metrics/icisn2027/final_kselect_heldout.csv and final_ablation.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.compute_icisn_final import EMB, KS, OUT, Bridge, pcs, perm_p, procrustes, rank_metrics


def main():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    meta = pd.read_csv(EMB / "ave_meta.csv")
    xt, yt = anc["X_text"].astype(np.float64), anc["Y_text"].astype(np.float64)
    xa_f, yi_f = flk["X_audio"].astype(np.float64), flk["Y_image"].astype(np.float64)
    xa_a, yi_a = ave["X_audio_full"].astype(np.float64), ave["Y_image_mean5"].astype(np.float64)
    split = meta["split"].to_numpy()
    br = Bridge(xt, yt)

    # ---- 1. Held-out k selection: choose k on AVE-train (3,312 clips) only ----
    sets = {"AVE-train": (xa_a[split == "train"], yi_a[split == "train"]),
            "AVE-val": (xa_a[split == "val"], yi_a[split == "val"]),
            "AVE-test": (xa_a[split == "test"], yi_a[split == "test"]),
            "Flickr-5k": (xa_f, yi_f)}
    rows = []
    for name, (xa, yi) in sets.items():
        for k in KS:
            r = rank_metrics(*br.project(xa, yi, k, "modality_zero"))
            rows.append({"set": name, "n": len(xa), "k": k, "a2i_map": r["map_a2i"], "i2a_map": r["map_i2a"]})
    ks = pd.DataFrame(rows)
    ks.round(4).to_csv(OUT / "final_kselect_heldout.csv", index=False)
    tr = ks[ks.set == "AVE-train"].set_index("k")
    print(ks.round(2).pivot(index="k", columns="set", values=["a2i_map", "i2a_map"]).to_string())
    print("k chosen on AVE-train: A2I", int(tr.a2i_map.idxmax()), "I2A", int(tr.i2a_map.idxmax()))

    # ---- 2. One-factor ablation, final setting (k_A2I=128, k_I2A=192, cosine) ----
    KA, KI = 128, 192
    mx, my = br.mx, br.my
    xc, yc = xt - mx, yt - my
    ols = {k: np.linalg.lstsq(xc @ br.vx[:, :k], yc @ br.vy[:, :k], rcond=None)[0] for k in (KA, KI)}
    # uncentered PCA + OP at the same k (centering removed, PCA kept)
    _, vxu = pcs(xt); _, vyu = pcs(yt)
    unc = {k: (vxu[:, :k], vyu[:, :k], procrustes(xt @ vxu[:, :k], yt @ vyu[:, :k])) for k in (KA, KI)}

    def variant(name, xa, yi, k):
        vx, vy, w = br.maps[k]
        ma, mi = xa.mean(0, keepdims=True), yi.mean(0, keepdims=True)
        if name == "full":
            return (xa - ma) @ vx @ w, (yi - mi) @ vy
        if name == "no_center":
            vxk, vyk, wk = unc[k]
            return xa @ vxk @ wk, yi @ vyk
        if name == "anchor_mean":
            return (xa - mx) @ vx @ w, (yi - my) @ vy
        if name == "no_pca":
            vx5, vy5, w5 = br.maps[512]
            return (xa - ma) @ vx5 @ w5, (yi - mi) @ vy5
        if name == "ols":
            return (xa - ma) @ vx @ ols[k], (yi - mi) @ vy
        if name == "naive":
            return xa @ br.w_unc, yi
        raise ValueError(name)

    names = ["full", "no_center", "anchor_mean", "no_pca", "ols", "naive"]
    rows = []
    for ds, (xa, yi) in {"Flickr-5k": (xa_f, yi_f), "AVE": (xa_a, yi_a)}.items():
        ref = {}
        for nm in names:
            ra = rank_metrics(*variant(nm, xa, yi, KA))
            ri = rank_metrics(*variant(nm, xa, yi, KI))
            if nm == "full":
                ref = (ra["rr_a2i"], ri["rr_i2a"], ra["map_a2i"], ri["map_i2a"])
            rows.append({"dataset": ds, "variant": nm,
                         "a2i_r1": ra["r1_a2i"], "a2i_r5": ra["r5_a2i"],
                         "i2a_r1": ri["r1_i2a"], "i2a_r5": ri["r5_i2a"],
                         "a2i_map": ra["map_a2i"], "d_a2i": ra["map_a2i"] - ref[2],
                         "p_a2i": perm_p(ref[0], ra["rr_a2i"]),
                         "i2a_map": ri["map_i2a"], "d_i2a": ri["map_i2a"] - ref[3],
                         "p_i2a": perm_p(ref[1], ri["rr_i2a"]),
                         "a2i_skew": ra["skew_a2i"], "i2a_skew": ri["skew_i2a"]})
    ab = pd.DataFrame(rows)
    ab.round(4).to_csv(OUT / "final_ablation.csv", index=False)
    print(ab.round(3).to_string())


if __name__ == "__main__":
    main()
