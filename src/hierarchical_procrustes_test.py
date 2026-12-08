"""Hierarchical Orthogonal Procrustes (global W0 -> local cluster rotations R_c) vs 512-d modality-mean global OP.

Everything is learned from the 10,192 text anchors only (0 audio-image pairs). Pure cosine scoring, no CSLS.
Stages (run from project root, e.g. `py src/hierarchical_procrustes_test.py --stage val`):
  val     text-anchor 80/20 split: which (C, gamma, tau) reconstructs held-out text pairs best (Variant A)
  flickr  Variant A sweep on Flickr-SoundNet (inductive 1000 cal / 4000 test, seeds 42/123/2026, + full-5000)
  varb    Variant B sweep (beta) on the top-2 Variant-A configs
  final   AVE (cross-dataset inductive + full-4097), paired bootstrap, diagnostics, summary table
Outputs: outputs/hierarchical_op/{results.csv, bootstrap_summary.json, state.json, val_results.csv}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / "outputs" / "embeddings"
OUT = ROOT / "outputs" / "hierarchical_op"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 123, 2026)
CS, GAMMAS, TAUS, BETAS = (4, 8, 16), (0.1, 0.3, 0.5, 0.7), (0.05, 0.1, 0.2), (0.1, 0.25, 0.5)
NBOOT = 2000


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def procrustes(x, y):
    u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    return u @ vt


def softmax(s):
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ model fitting (anchors only)
class Hier:
    def __init__(self, xt, yt):
        self.mu_x, self.mu_y = xt.mean(0, keepdims=True), yt.mean(0, keepdims=True)
        xc, yc = xt - self.mu_x, yt - self.mu_y
        self.w0 = procrustes(xc, yc)
        self.zt, self.yc = xc @ self.w0, yc
        self.emb = l2n(l2n(self.zt) + l2n(self.yc))
        self.cache = {}

    def kmeans(self, c, iters=40, seed=0):
        if c in self.cache:
            return self.cache[c]
        rng = np.random.default_rng(seed)
        d = self.emb
        cent = [d[rng.integers(len(d))]]
        for _ in range(c - 1):  # k-means++ on cosine distance
            dist = 1 - np.max(d @ np.array(cent).T, axis=1)
            cent.append(d[rng.choice(len(d), p=np.maximum(dist, 0) / np.maximum(dist, 0).sum())])
        m = l2n(np.array(cent))
        for _ in range(iters):
            lab = np.argmax(d @ m.T, axis=1)
            new = np.array([l2n(d[lab == k].sum(0)) if np.any(lab == k) else m[k] for k in range(c)])
            if np.allclose(new, m, atol=1e-7):
                break
            m = new
        lab = np.argmax(d @ m.T, axis=1)
        self.cache[c] = (m, lab)
        return m, lab

    def fit(self, c, gamma):
        m, lab = self.kmeans(c)
        rs, deltas, sizes = [], [], []
        for k in range(c):
            zk, yk = self.zt[lab == k], self.yc[lab == k]
            n = len(zk)
            mk = zk.T @ yk / n
            smax = np.linalg.svd(mk, compute_uv=False)[0]
            mreg = (1 - gamma) * mk / smax + gamma * np.eye(mk.shape[0])
            u, _, vt = np.linalg.svd(mreg)
            rs.append(u @ vt)
            deltas.append(yk.mean(0) - zk.mean(0))
            sizes.append(n)
        return dict(c=c, gamma=gamma, m=m, r=np.array(rs), delta=np.array(deltas), sizes=sizes)


def precompute(w0, mdl, a_c, y_c):
    z = a_c @ w0
    zr = np.einsum("nd,cde->nce", z, mdl["r"])
    yr = np.einsum("nd,ced->nce", y_c, mdl["r"])  # y @ R_c^T
    dr = np.einsum("cd,ced->ce", mdl["delta"], mdl["r"])  # delta_c @ R_c^T
    return dict(z=z, zr=zr, yr=yr, dr=dr)


def hier_scores(w0, mdl, pre, a_c, y_c, tau, beta):
    """Returns (A2I query embeddings, I2A query embeddings)."""
    m = mdl["m"]
    al_a = softmax(l2n(pre["z"]) @ m.T / tau)
    yhat = np.einsum("nc,nce->ne", al_a, pre["zr"]) + beta * (al_a @ mdl["delta"])
    al_i = softmax(l2n(y_c) @ m.T / tau)
    xr = np.einsum("nc,nce->ne", al_i, pre["yr"]) - beta * (al_i @ pre["dr"])
    return l2n(yhat), l2n(xr @ w0.T), al_a, al_i


def rank_arrays(q, g):
    m = l2n(q) @ l2n(g).T
    d = np.diag(m)
    return np.sum(m > d[:, None], axis=1) + 1


def metrics(rank):
    return {"r1": np.mean(rank <= 1) * 100, "r5": np.mean(rank <= 5) * 100, "r10": np.mean(rank <= 10) * 100,
            "map": np.mean(1.0 / rank) * 100, "mrr": np.mean(1.0 / rank) * 100}


def eval_pair(w0, mdl, pre, a_c, y_c, tau, beta):
    yq, xq, _, _ = hier_scores(w0, mdl, pre, a_c, y_c, tau, beta)
    return rank_arrays(yq, y_c), rank_arrays(xq, a_c)  # (A2I ranks, I2A ranks)


def baseline_ranks(w0, a_c, y_c):
    return rank_arrays(a_c @ w0, y_c), rank_arrays(y_c @ w0.T, a_c)


def row(setting, seed, method, cfg, r_a2i, r_i2a):
    out = dict(setting=setting, seed=seed, method=method, **cfg)
    for d, r in (("a2i", r_a2i), ("i2a", r_i2a)):
        for k, v in metrics(r).items():
            out[f"{d}_{k}"] = v
    out["avg_map"] = (out["a2i_map"] + out["i2a_map"]) / 2
    return out


# ------------------------------------------------------------------ data
def load():
    anc = np.load(EMB / "anchor_embeddings.npz")
    flk = np.load(EMB / "flickr_embeddings.npz")
    ave = np.load(EMB / "ave_embeddings.npz")
    f64 = lambda x: np.asarray(x, dtype=np.float64)
    return (f64(anc["X_text"]), f64(anc["Y_text"]), f64(flk["X_audio"]), f64(flk["Y_image"]),
            f64(ave["X_audio_full"]), f64(ave["Y_image_mean5"]))


def flickr_settings(xa, yi):
    """Yield (setting, seed, a_c, y_c): inductive splits (mu from 1000 cal, evaluate on 4000 test) and full-5000."""
    for s in SEEDS:
        p = np.random.default_rng(s).permutation(len(xa))
        cal, te = p[:1000], p[1000:]
        mu_a, mu_i = xa[cal].mean(0, keepdims=True), yi[cal].mean(0, keepdims=True)
        yield "flickr_inductive", s, xa[te] - mu_a, yi[te] - mu_i
    yield "flickr_full5000", 0, xa - xa.mean(0, keepdims=True), yi - yi.mean(0, keepdims=True)


def cfg_of(c, g, t, b=0.0, variant="A"):
    return dict(variant=variant, C=c, gamma=g, tau=t, beta=b)


# ------------------------------------------------------------------ stages
def stage_val(xt, yt):
    rng = np.random.default_rng(0)
    p = rng.permutation(len(xt))
    ntr = int(0.8 * len(xt))
    tr, va = p[:ntr], p[ntr:]
    h = Hier(xt[tr], yt[tr])
    a_c, y_c = xt[va] - h.mu_x, yt[va] - h.mu_y
    base = baseline_ranks(h.w0, a_c, y_c)
    rows = [dict(row("anchor_val", 0, "global_op", cfg_of(0, 0, 0, 0, "-"), *base),
                 cos=float(np.mean(np.sum(l2n(a_c @ h.w0) * l2n(y_c), axis=1))))]
    for c in CS:
        for g in GAMMAS:
            mdl = h.fit(c, g)
            pre = precompute(h.w0, mdl, a_c, y_c)
            for t in TAUS:
                yq, xq, _, _ = hier_scores(h.w0, mdl, pre, a_c, y_c, t, 0.0)
                r = dict(row("anchor_val", 0, "hier_A", cfg_of(c, g, t), rank_arrays(yq, y_c), rank_arrays(xq, a_c)),
                         cos=float(np.mean(np.sum(yq * l2n(y_c), axis=1))))
                rows.append(r)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "val_results.csv", index=False)
    return df


def stage_flickr(xt, yt, xa, yi, st):
    h = Hier(xt, yt)
    sets = list(flickr_settings(xa, yi))
    rows = []
    for setting, seed, a_c, y_c in sets:
        rows.append(row(setting, seed, "global_op", cfg_of(0, 0, 0, 0, "-"), *baseline_ranks(h.w0, a_c, y_c)))
    for c in CS:
        for g in GAMMAS:
            mdl = h.fit(c, g)
            for setting, seed, a_c, y_c in sets:
                pre = precompute(h.w0, mdl, a_c, y_c)
                for t in TAUS:
                    rows.append(row(setting, seed, "hier_A", cfg_of(c, g, t), *eval_pair(h.w0, mdl, pre, a_c, y_c, t, 0.0)))
    return pd.DataFrame(rows)


def stage_varb(xt, yt, xa, yi, tops):
    h = Hier(xt, yt)
    sets = list(flickr_settings(xa, yi))
    rows = []
    for (c, g, t) in tops:
        mdl = h.fit(c, g)
        for setting, seed, a_c, y_c in sets:
            pre = precompute(h.w0, mdl, a_c, y_c)
            for b in BETAS:
                rows.append(row(setting, seed, "hier_B", cfg_of(c, g, t, b, "B"), *eval_pair(h.w0, mdl, pre, a_c, y_c, t, b)))
    return pd.DataFrame(rows)


def boot(rr_a, rr_b, seed=0):
    """Paired bootstrap on per-query reciprocal rank: delta (b - a) in mAP points."""
    d = rr_b - rr_a
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.concatenate([d[rng.integers(0, n, size=(500, n))].mean(1) for _ in range(NBOOT // 500)]) * 100
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(delta_map=float(d.mean() * 100), ci_lo=float(lo), ci_hi=float(hi),
                p_two_sided=float(min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))),
                p_one_sided=float((means <= 0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["val", "flickr", "varb", "final"])
    stage = ap.parse_args().stage
    xt, yt, xa_f, yi_f, xa_a, yi_a = load()
    stf = OUT / "state.json"
    st = json.loads(stf.read_text()) if stf.exists() else {}

    if stage == "val":
        df = stage_val(xt, yt)
        base = df[df.method == "global_op"].iloc[0]
        h = df[df.method == "hier_A"].copy()
        h["val_mrr"] = (h.a2i_mrr + h.i2a_mrr) / 2
        h = h.sort_values("val_mrr", ascending=False)
        st["val_top"] = [[int(r.C), float(r.gamma), float(r.tau)] for r in h.head(3).itertuples()]
        stf.write_text(json.dumps(st, indent=1))
        print("baseline  A2I MRR %.3f  I2A MRR %.3f  R@1 %.3f/%.3f  cos %.4f" % (base.a2i_mrr, base.i2a_mrr, base.a2i_r1, base.i2a_r1, base.cos))
        print(h[["C", "gamma", "tau", "a2i_mrr", "i2a_mrr", "a2i_r1", "i2a_r1", "cos", "val_mrr"]].head(10).round(3).to_string(index=False))
        print("worst:"); print(h[["C", "gamma", "tau", "a2i_mrr", "i2a_mrr", "cos", "val_mrr"]].tail(3).round(3).to_string(index=False))
        print("n configs better than baseline (both dirs MRR):", int(((h.a2i_mrr > base.a2i_mrr) & (h.i2a_mrr > base.i2a_mrr)).sum()), "/", len(h))

    elif stage == "flickr":
        df = stage_flickr(xt, yt, xa_f, yi_f, st)
        df.round(4).to_csv(OUT / "results_flickr_A.csv", index=False)
        ind = df[df.setting == "flickr_inductive"]
        base = ind[ind.method == "global_op"][["a2i_map", "i2a_map", "avg_map", "a2i_r1", "i2a_r1"]].mean()
        agg = ind[ind.method == "hier_A"].groupby(["C", "gamma", "tau"])[["a2i_map", "i2a_map", "avg_map", "a2i_r1", "i2a_r1"]].mean().reset_index()
        agg = agg.sort_values("avg_map", ascending=False)
        st["oracle_top"] = [[int(r.C), float(r.gamma), float(r.tau)] for r in agg.head(2).itertuples()]
        stf.write_text(json.dumps(st, indent=1))
        print("baseline (mean over 3 seeds):"); print(base.round(3).to_string())
        print(agg.head(8).round(3).to_string(index=False)); print("worst"); print(agg.tail(3).round(3).to_string(index=False))
        print("configs with avg_map > baseline:", int((agg.avg_map > base.avg_map).sum()), "/", len(agg))
        vt = st["val_top"][0]
        sel = agg[(agg.C == vt[0]) & (agg.gamma == vt[1]) & (agg.tau == vt[2])]
        print("val-selected config", vt, "->"); print(sel.round(3).to_string(index=False))

    elif stage == "varb":
        tops = [tuple(x) for x in st["oracle_top"]]
        vt = tuple(st["val_top"][0])
        if vt not in tops:
            tops.append(vt)
        df = stage_varb(xt, yt, xa_f, yi_f, tops)
        df.round(4).to_csv(OUT / "results_flickr_B.csv", index=False)
        ind = df[df.setting == "flickr_inductive"]
        agg = ind.groupby(["C", "gamma", "tau", "beta"])[["a2i_map", "i2a_map", "avg_map", "a2i_r1", "i2a_r1"]].mean().reset_index()
        agg = agg.sort_values("avg_map", ascending=False)
        a = pd.read_csv(OUT / "results_flickr_A.csv")
        a = a[(a.setting == "flickr_inductive") & (a.method == "hier_A")].groupby(["C", "gamma", "tau"]).avg_map.mean()
        agg["A_same_cfg_avg_map"] = [a[(r.C, r.gamma, r.tau)] for r in agg.itertuples()]
        base = pd.read_csv(OUT / "results_flickr_A.csv")
        base = base[(base.setting == "flickr_inductive") & (base.method == "global_op")].avg_map.mean()
        print("baseline avg_map %.3f" % base); print(agg.round(3).to_string(index=False))
        best = agg.iloc[0]
        st["B_best"] = [int(best.C), float(best.gamma), float(best.tau), float(best.beta)]
        stf.write_text(json.dumps(st, indent=1))

    elif stage == "final":
        final(xt, yt, xa_f, yi_f, xa_a, yi_a, st)


def entropy_stats(al):
    p = np.clip(al, 1e-12, 1)
    h = -(p * np.log(p)).sum(1)
    mean_al = al.mean(0)
    return dict(mean_entropy=float(h.mean()), max_entropy=float(np.log(al.shape[1])),
                effective_clusters_used=float(np.exp(-(np.clip(mean_al, 1e-12, 1) * np.log(np.clip(mean_al, 1e-12, 1))).sum())),
                frac_argmax=[float(np.mean(al.argmax(1) == k)) for k in range(al.shape[1])])


def final(xt, yt, xa_f, yi_f, xa_a, yi_a, st):
    h = Hier(xt, yt)
    # config sets: val-selected A, oracle-best A (Flickr-inductive test), and the best B from the Flickr sweep
    cfgs = {"A_val": ("A", *st["val_top"][0], 0.0), "A_oracle": ("A", *st["oracle_top"][0], 0.0)}
    b = st["B_best"]
    cfgs["B_best"] = ("B", b[0], b[1], b[2], b[3])
    mu_f_a, mu_f_i = xa_f.mean(0, keepdims=True), yi_f.mean(0, keepdims=True)
    sets = list(flickr_settings(xa_f, yi_f))
    sets.append(("ave_cross_inductive", 0, xa_a - mu_f_a, yi_a - mu_f_i))  # mu from Flickr, 0 AVE samples
    sets.append(("ave_full4097", 0, xa_a - xa_a.mean(0, keepdims=True), yi_a - yi_a.mean(0, keepdims=True)))
    rows, summary, diag = [], {"configs": {k: dict(variant=v[0], C=v[1], gamma=v[2], tau=v[3], beta=v[4]) for k, v in cfgs.items()}, "bootstrap": []}, {}
    for setting, seed, a_c, y_c in sets:
        rb = baseline_ranks(h.w0, a_c, y_c)
        rows.append(row(setting, seed, "global_op", cfg_of(0, 0, 0, 0, "-"), *rb))
        for name, (var, c, g, t, be) in cfgs.items():
            mdl = h.fit(c, g)
            pre = precompute(h.w0, mdl, a_c, y_c)
            ra = eval_pair(h.w0, mdl, pre, a_c, y_c, t, be)
            rows.append(row(setting, seed, name, cfg_of(c, g, t, be, var), *ra))
            for d, i in (("a2i", 0), ("i2a", 1)):
                bs = boot(1.0 / rb[i], 1.0 / ra[i], seed=seed)
                summary["bootstrap"].append(dict(setting=setting, seed=seed, config=name, direction=d,
                                                 base_map=float(np.mean(1.0 / rb[i]) * 100), cfg_map=float(np.mean(1.0 / ra[i]) * 100), **bs))
            if setting == "flickr_full5000":
                _, _, al_a, al_i = hier_scores(h.w0, mdl, pre, a_c, y_c, t, be)
                diag[name] = dict(cluster_sizes=mdl["sizes"],
                                  mean_R_minus_I_fro=float(np.mean([np.linalg.norm(r - np.eye(512)) for r in mdl["r"]])),
                                  R_minus_I_fro_per_cluster=[float(np.linalg.norm(r - np.eye(512))) for r in mdl["r"]],
                                  gating_audio=entropy_stats(al_a), gating_image=entropy_stats(al_i))
    summary["diagnostics"] = diag
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "results.csv", index=False)
    # merge sweep results into results.csv for completeness
    parts = [pd.read_csv(OUT / f) for f in ("results_flickr_A.csv", "results_flickr_B.csv") if (OUT / f).exists()]
    pd.concat([df] + parts, ignore_index=True).round(4).to_csv(OUT / "results.csv", index=False)
    (OUT / "bootstrap_summary.json").write_text(json.dumps(summary, indent=1))
    bt = pd.DataFrame(summary["bootstrap"])
    print(bt.round(3).to_string(index=False))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "R_minus_I_fro_per_cluster"} for k, v in diag.items()}, indent=1)[:6000])


if __name__ == "__main__":
    main()
