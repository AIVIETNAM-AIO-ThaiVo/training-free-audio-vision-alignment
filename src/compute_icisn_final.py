"""ICISN 2027 final metrics: main results + two analysis hypotheses.

Setting: modality-mean centering + directional Orthogonal Procrustes on PCA
subspaces of the centered text anchors, plain cosine scoring (no CSLS).
k is swept over {128, 192, 256, 512}; for each direction we keep the k with the
highest mAP averaged over Flickr-5k and AVE.

Run from project root:  py -m src.compute_icisn_final
Writes to outputs/paper_metrics/icisn2027/final_*.{csv,json}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / "outputs" / "embeddings"
OUT = ROOT / "outputs" / "paper_metrics" / "icisn2027"
OUT.mkdir(parents=True, exist_ok=True)

KS = [128, 192, 256, 512]
N_BOOT, N_PERM = 1000, 10000


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def procrustes(x, y):
    u, _, vt = np.linalg.svd(x.astype(np.float64).T @ y.astype(np.float64), full_matrices=False)
    return u @ vt


def pcs(x_centered):
    _, s, vt = np.linalg.svd(x_centered.astype(np.float64), full_matrices=False)
    return s, vt.T


def rank_metrics(a, b):
    """Cosine retrieval between paired rows of a (audio) and b (image)."""
    m = l2n(a) @ l2n(b).T
    d = np.diag(m)
    rank_a2i = np.sum(m > d[:, None], axis=1) + 1
    rank_i2a = np.sum(m.T > d[:, None], axis=1) + 1
    n = m.shape[0]
    out = {"rr_a2i": 1.0 / rank_a2i, "rr_i2a": 1.0 / rank_i2a,
           "r1_a2i": np.mean(rank_a2i <= 1) * 100, "r5_a2i": np.mean(rank_a2i <= 5) * 100,
           "r1_i2a": np.mean(rank_i2a <= 1) * 100, "r5_i2a": np.mean(rank_i2a <= 5) * 100}
    for name, mm in (("a2i", m), ("i2a", m.T)):
        top = np.argpartition(mm, -10, axis=1)[:, -10:]
        cnt = np.bincount(top.ravel(), minlength=n).astype(np.float64)  # N_10 k-occurrence of gallery items
        out[f"nk_{name}"] = cnt
        out[f"skew_{name}"] = float(np.mean(((cnt - cnt.mean()) / cnt.std()) ** 3))
        out[f"maxhub_{name}"] = int(cnt.max())
        out[f"antihub_{name}"] = float(np.mean(cnt == 0) * 100)
    out["map_a2i"] = out["rr_a2i"].mean() * 100
    out["map_i2a"] = out["rr_i2a"].mean() * 100
    return out


def boot_std(rr, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rr), size=(N_BOOT, len(rr)))
    return float(rr[idx].mean(axis=1).std() * 100)


def perm_p(rr1, rr2, seed=42):
    """Two-sided paired sign-flip permutation test on per-query reciprocal ranks."""
    diff = rr1 - rr2
    obs = abs(diff.mean())
    if obs < 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(diff)))
    return float((np.sum(np.abs((signs * diff).mean(axis=1)) >= obs) + 1) / (N_PERM + 1))


class Bridge:
    def __init__(self, xt, yt):
        self.mx, self.my = xt.mean(0, keepdims=True), yt.mean(0, keepdims=True)
        xc, yc = xt - self.mx, yt - self.my
        self.sx, self.vx = pcs(xc)
        self.sy, self.vy = pcs(yc)
        self.maps = {k: (self.vx[:, :k], self.vy[:, :k], procrustes(xc @ self.vx[:, :k], yc @ self.vy[:, :k]))
                     for k in KS}
        self.w_unc = procrustes(xt, yt)

    def project(self, xa, yi, k, centering, mu_a=None, mu_i=None):
        if centering == "uncentered":
            return xa @ self.w_unc, yi
        vx, vy, w = self.maps[k]
        mu_a = xa.mean(0, keepdims=True) if mu_a is None else mu_a
        mu_i = yi.mean(0, keepdims=True) if mu_i is None else mu_i
        return (xa - mu_a) @ vx @ w, (yi - mu_i) @ vy


def evaluate(br, xa, yi, k_a2i, k_i2a, centering="modality_zero"):
    ra = rank_metrics(*br.project(xa, yi, k_a2i, centering))
    ri = ra if k_i2a == k_a2i else rank_metrics(*br.project(xa, yi, k_i2a, centering))
    return ra, ri


def row(ra, ri):
    return {"a2i_r1": ra["r1_a2i"], "a2i_r5": ra["r5_a2i"], "a2i_map": ra["map_a2i"],
            "a2i_map_bstd": boot_std(ra["rr_a2i"]), "a2i_skew": ra["skew_a2i"], "a2i_maxhub": ra["maxhub_a2i"],
            "a2i_antihub_pct": ra["antihub_a2i"],
            "i2a_r1": ri["r1_i2a"], "i2a_r5": ri["r5_i2a"], "i2a_map": ri["map_i2a"],
            "i2a_map_bstd": boot_std(ri["rr_i2a"]), "i2a_skew": ri["skew_i2a"], "i2a_maxhub": ri["maxhub_i2a"],
            "i2a_antihub_pct": ri["antihub_i2a"]}


def participation_ratio(s):
    lam = s ** 2
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def main():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    xt, yt = anc["X_text"].astype(np.float64), anc["Y_text"].astype(np.float64)
    data = {"Flickr-5k": (flk["X_audio"].astype(np.float64), flk["Y_image"].astype(np.float64)),
            "AVE": (ave["X_audio_full"].astype(np.float64), ave["Y_image_mean5"].astype(np.float64))}
    br = Bridge(xt, yt)
    summary = {}

    # ---------------- PCA sweep (centered, cosine) and k selection ----------------
    sweep = []
    for ds, (xa, yi) in data.items():
        for k in KS:
            r = rank_metrics(*br.project(xa, yi, k, "modality_zero"))
            sweep.append({"dataset": ds, "k": k,
                          "a2i_map": r["map_a2i"], "a2i_bstd": boot_std(r["rr_a2i"]),
                          "a2i_r1": r["r1_a2i"], "a2i_r5": r["r5_a2i"],
                          "a2i_skew": r["skew_a2i"], "a2i_maxhub": r["maxhub_a2i"], "a2i_antihub": r["antihub_a2i"],
                          "i2a_map": r["map_i2a"], "i2a_bstd": boot_std(r["rr_i2a"]),
                          "i2a_r1": r["r1_i2a"], "i2a_r5": r["r5_i2a"],
                          "i2a_skew": r["skew_i2a"], "i2a_maxhub": r["maxhub_i2a"], "i2a_antihub": r["antihub_i2a"]})
    sw = pd.DataFrame(sweep)
    mean_k = sw.groupby("k")[["a2i_map", "i2a_map"]].mean()
    k_a2i, k_i2a = int(mean_k.a2i_map.idxmax()), int(mean_k.i2a_map.idxmax())
    summary["k_selection_mean_map"] = {c: {str(k): round(float(v), 4) for k, v in mean_k[c].items()} for c in mean_k}
    summary["k_a2i"], summary["k_i2a"] = k_a2i, k_i2a
    for ds, (xa, yi) in data.items():
        r_full = rank_metrics(*br.project(xa, yi, 512, "modality_zero"))
        ra = rank_metrics(*br.project(xa, yi, k_a2i, "modality_zero"))
        ri = rank_metrics(*br.project(xa, yi, k_i2a, "modality_zero"))
        summary[f"p_selected_vs_512_{ds}"] = {"a2i": perm_p(ra["rr_a2i"], r_full["rr_a2i"]),
                                              "i2a": perm_p(ri["rr_i2a"], r_full["rr_i2a"])}
    sw.round(4).to_csv(OUT / "final_pca_sweep.csv", index=False)
    print(sw.round(2).to_string())
    print("selected k:", k_a2i, k_i2a)

    # ---------------- Runtime (CPU) ----------------
    def fit(k):
        mx, my = xt.mean(0, keepdims=True), yt.mean(0, keepdims=True)
        xc, yc = xt - mx, yt - my
        if k == 512:
            return procrustes(xc, yc)
        _, vx = pcs(xc); _, vy = pcs(yc)
        return procrustes(xc @ vx[:, :k], yc @ vy[:, :k])
    for k in sorted({k_a2i, k_i2a}):
        ts = []
        for _ in range(10):
            t0 = time.perf_counter(); fit(k); ts.append(time.perf_counter() - t0)
        summary[f"fit_time_s_k{k}"] = {"mean": float(np.mean(ts)), "std": float(np.std(ts))}

    # ---------------- Main results ----------------
    specs = [("Naive OP (uncentered, 512-d)", 512, 512, "uncentered"),
             ("Ours", k_a2i, k_i2a, "modality_zero")]
    rows, rr = [], {}
    for name, ka, ki, cen in specs:
        for ds, (xa, yi) in data.items():
            ra, ri = evaluate(br, xa, yi, ka, ki, cen)
            rr[(name, ds)] = (ra["rr_a2i"], ri["rr_i2a"])
            rows.append({"method": name, "dataset": ds, "k_a2i": ka, "k_i2a": ki, **row(ra, ri)})
    df = pd.DataFrame(rows)
    for ds in data:
        b, c = rr[(specs[0][0], ds)], rr[("Ours", ds)]
        m = (df.method == "Ours") & (df.dataset == ds)
        df.loc[m, "p_a2i_vs_naive"] = perm_p(c[0], b[0])
        df.loc[m, "p_i2a_vs_naive"] = perm_p(c[1], b[1])
    df.round(4).to_csv(OUT / "final_main_results.csv", index=False)
    print(df.round(2).to_string())

    # ---------------- H1: centering (first moment) vs hubness; 512-d isolates centering ----------------
    h1, nk = [], {}
    for ds, (xa, yi) in data.items():
        res = {}
        for cen in ("uncentered", "modality_zero"):
            a, i = br.project(xa, yi, 512, cen)
            r = rank_metrics(a, i)
            res[cen] = r
            gap = float(np.linalg.norm(l2n(a).mean(0) - l2n(i).mean(0)))
            h1.append({"dataset": ds, "centering": cen, "k": 512, "centroid_gap_l2": gap, **row(r, r)})
            nk[f"{ds}|{cen}|a2i"] = r["nk_a2i"].tolist()
            nk[f"{ds}|{cen}|i2a"] = r["nk_i2a"].tolist()
        h1[-1]["p_a2i_vs_unc"] = perm_p(res["modality_zero"]["rr_a2i"], res["uncentered"]["rr_a2i"])
        h1[-1]["p_i2a_vs_unc"] = perm_p(res["modality_zero"]["rr_i2a"], res["uncentered"]["rr_i2a"])
    h1df = pd.DataFrame(h1)
    h1df.round(4).to_csv(OUT / "final_h1_centering_hubness.csv", index=False)
    (OUT / "final_h1_kocc.json").write_text(json.dumps(nk))
    print(h1df.round(3).to_string())
    summary["raw_centroid_norms"] = {
        "clap_text": float(np.linalg.norm(xt.mean(0))), "clip_text": float(np.linalg.norm(yt.mean(0))),
        "clap_audio_flickr": float(np.linalg.norm(data["Flickr-5k"][0].mean(0))),
        "clip_image_flickr": float(np.linalg.norm(data["Flickr-5k"][1].mean(0)))}

    # Inductive calibration: Flickr 1,000-item unlabeled pool / 4,000 disjoint test, 5 seeds.
    xa, yi = data["Flickr-5k"]
    cal = []
    for seed in [42, 123, 2026, 7, 99]:
        perm = np.random.default_rng(seed).permutation(len(xa))
        pool, te = perm[:1000], perm[1000:]
        xa_te, yi_te = xa[te], yi[te]

        def run(cen, mu_a=None, mu_i=None):
            ra = rank_metrics(*br.project(xa_te, yi_te, k_a2i, cen, mu_a, mu_i))
            ri = rank_metrics(*br.project(xa_te, yi_te, k_i2a, cen, mu_a, mu_i))
            return ra["map_a2i"], ri["map_i2a"]

        a, b = run("modality_zero")
        cal.append({"seed": seed, "regime": "oracle", "n_cal": 4000, "map_a2i": a, "map_i2a": b})
        a, b = run("uncentered")
        cal.append({"seed": seed, "regime": "uncentered", "n_cal": 0, "map_a2i": a, "map_i2a": b})
        for n_cal in [10, 25, 50, 100, 250, 500, 1000]:
            sub = pool[:n_cal]
            mu_a, mu_i = xa[sub].mean(0, keepdims=True), yi[sub].mean(0, keepdims=True)
            a, b = run("modality_zero", mu_a, mu_i)
            cal.append({"seed": seed, "regime": "inductive", "n_cal": n_cal, "map_a2i": a, "map_i2a": b,
                        "mu_err_audio": float(np.linalg.norm(mu_a[0] - xa_te.mean(0))),
                        "mu_err_image": float(np.linalg.norm(mu_i[0] - yi_te.mean(0)))})
    cal = pd.DataFrame(cal)
    cal.to_csv(OUT / "final_h1_calibration_raw.csv", index=False)
    cs = cal.groupby(["regime", "n_cal"]).agg(
        map_a2i=("map_a2i", "mean"), map_a2i_std=("map_a2i", "std"),
        map_i2a=("map_i2a", "mean"), map_i2a_std=("map_i2a", "std"),
        mu_err_audio=("mu_err_audio", "mean"), mu_err_image=("mu_err_image", "mean")).reset_index()
    cs.round(4).to_csv(OUT / "final_h1_calibration_summary.csv", index=False)
    print(cs.round(3).to_string())

    # ---------------- H2: rank mismatch / spectral tail ----------------
    summary["pr_clap_text"] = participation_ratio(br.sx)
    summary["pr_clip_text"] = participation_ratio(br.sy)
    ev_x = np.cumsum(br.sx ** 2) / np.sum(br.sx ** 2)
    ev_y = np.cumsum(br.sy ** 2) / np.sum(br.sy ** 2)
    summary["cum_ev"] = {str(k): {"clap": float(ev_x[k - 1]), "clip": float(ev_y[k - 1])} for k in KS}
    summary["k_for_99pct"] = {"clap": int(np.searchsorted(ev_x, 0.99) + 1), "clip": int(np.searchsorted(ev_y, 0.99) + 1)}
    pd.DataFrame({"pc": np.arange(1, 513), "var_clap": br.sx ** 2 / np.sum(br.sx ** 2),
                  "var_clip": br.sy ** 2 / np.sum(br.sy ** 2), "cum_clap": ev_x, "cum_clip": ev_y}
                 ).to_csv(OUT / "final_h2_spectrum.csv", index=False)

    # Held-out per-PC alignment (5-fold CV over anchors, full 512-d centered OP).
    folds = np.array_split(np.random.default_rng(0).permutation(len(xt)), 5)
    P_a, T_a, P_i, T_i = [], [], [], []
    for f in range(5):
        te = folds[f]; tr = np.concatenate([folds[g] for g in range(5) if g != f])
        mx, my = xt[tr].mean(0, keepdims=True), yt[tr].mean(0, keepdims=True)
        w = procrustes(xt[tr] - mx, yt[tr] - my)
        _, vy_tr = pcs(yt[tr] - my); _, vx_tr = pcs(xt[tr] - mx)
        P_a.append((xt[te] - mx) @ w @ vy_tr); T_a.append((yt[te] - my) @ vy_tr)
        P_i.append((yt[te] - my) @ w.T @ vx_tr); T_i.append((xt[te] - mx) @ vx_tr)

    def per_pc_r(p, t):
        p, t = np.concatenate(p), np.concatenate(t)
        p, t = p - p.mean(0), t - t.mean(0)
        return (p * t).sum(0) / (np.linalg.norm(p, axis=0) * np.linalg.norm(t, axis=0) + 1e-12)

    r_a2i, r_i2a = per_pc_r(P_a, T_a), per_pc_r(P_i, T_i)
    pd.DataFrame({"pc": np.arange(1, 513), "r_a2i_clip_pcs": r_a2i, "r_i2a_clap_pcs": r_i2a}
                 ).to_csv(OUT / "final_h2_per_pc_r.csv", index=False)
    bands = [(1, 16), (17, 64), (65, 128), (129, 192), (193, 256), (257, 384), (385, 512)]
    summary["per_pc_r_bands"] = {f"{a}-{b}": {"a2i": float(r_a2i[a - 1:b].mean()), "i2a": float(r_i2a[a - 1:b].mean())}
                                 for a, b in bands}
    (OUT / "final_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
