"""Low-rank local rotations (Variant A, rank-r skew-symmetric / exp-map) to limit overfitting to text anchors.

For each cluster: R_c = SO(d) polar factor of the shrunk cross-covariance, then A_c = (R_c - R_c^T)/2 is truncated
to rank r (r even) with the angles recovered as arcsin(singular values) and mapped back with expm.
Everything is fitted on text anchors only; inference/scoring identical to Variant A (soft gating, pure cosine).
Run from project root:  py src/hierarchical_lowrank_test.py
Outputs: outputs/hierarchical_op/lowrank_results.csv, lowrank_bootstrap.json (and lowrank_log.txt via redirect).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hierarchical_procrustes_test import (OUT, SEEDS, Hier, baseline_ranks, boot, cfg_of, eval_pair,  # noqa: E402
                                           flickr_settings, l2n, load, precompute, rank_arrays, row)

RS = (4, 8, 16, 32, 64)
GAMMAS = (0.01, 0.05, 0.1, 0.3)


def lowrank_rotations(h, c, gamma, rs):
    """Returns {r: (C,d,d) float32 low-rank rotations}, full-rank (C,d,d) SO(d) rotations, sizes."""
    m, lab = h.kmeans(c)
    d = h.zt.shape[1]
    full, low, sizes = [], {r: [] for r in rs}, []
    for k in range(c):
        zk, yk = h.zt[lab == k], h.yc[lab == k]
        mk = zk.T @ yk / len(zk)
        smax = np.linalg.svd(mk, compute_uv=False)[0]
        mreg = (1 - gamma) * mk / smax + gamma * np.eye(d)
        u, _, vt = np.linalg.svd(mreg)
        rc = u @ vt
        if np.linalg.det(rc) < 0:
            u[:, -1] *= -1
            rc = u @ vt
        full.append(rc)
        sizes.append(int(len(zk)))
        ac = 0.5 * (rc - rc.T)
        ua, sa, vta = np.linalg.svd(ac, full_matrices=False)
        for r in rs:
            theta = np.arcsin(np.clip(sa[:r], 0.0, 1.0))
            al = (ua[:, :r] * theta) @ vta[:r, :]
            al = 0.5 * (al - al.T)
            rl = expm(al).astype(np.float32)
            err = np.linalg.norm(rl.T.astype(np.float64) @ rl.astype(np.float64) - np.eye(d))
            assert err < 1e-4, f"orthogonality error {err:.2e} (c={k}, r={r}, gamma={gamma})"
            low[r].append(rl)
    return {r: np.array(v) for r, v in low.items()}, np.array(full), sizes, m


def mdl_of(m, r_arr):
    return dict(m=m, r=r_arr.astype(np.float64), delta=np.zeros((len(m), r_arr.shape[1])))


def main():
    xt, yt, xa_f, yi_f, xa_a, yi_a = load()
    st = json.loads((OUT / "state.json").read_text())
    C, TAU = st["oracle_top"][0][0], st["oracle_top"][0][2]  # best (C, tau) of Variant A on Flickr
    print(f"Using C={C}, tau={TAU} (best Variant A on Flickr inductive)")

    # ---- Audio-image settings (fit on all anchors) ----
    h = Hier(xt, yt)
    mu_f_a, mu_f_i = xa_f.mean(0, keepdims=True), yi_f.mean(0, keepdims=True)
    sets = list(flickr_settings(xa_f, yi_f))
    sets.append(("ave_cross_inductive", 0, xa_a - mu_f_a, yi_a - mu_f_i))
    sets.append(("ave_full4097", 0, xa_a - xa_a.mean(0, keepdims=True), yi_a - yi_a.mean(0, keepdims=True)))

    # ---- Text-val split (80/20, same permutation as the Variant A val stage) ----
    p = np.random.default_rng(0).permutation(len(xt))
    ntr = int(0.8 * len(xt))
    htr = Hier(xt[p[:ntr]], yt[p[:ntr]])
    tv_a, tv_y = xt[p[ntr:]] - htr.mu_x, yt[p[ntr:]] - htr.mu_y
    tv_base = baseline_ranks(htr.w0, tv_a, tv_y)

    rows, fro = [], {}
    for setting, seed, a_c, y_c in sets:
        rows.append(row(setting, seed, "global_op", dict(variant="-", C=0, gamma=0, tau=0, beta=0, r=0), *baseline_ranks(h.w0, a_c, y_c)))
    rows.append(row("anchor_val", 0, "global_op", dict(variant="-", C=0, gamma=0, tau=0, beta=0, r=0), *tv_base))

    for g in GAMMAS:
        low, full, sizes, m = lowrank_rotations(h, C, g, RS)
        low_t, full_t, _, m_t = lowrank_rotations(htr, C, g, RS)
        eye = np.eye(full.shape[1])
        fro[g] = {"sizes": sizes, "full_rank_fro": float(np.mean([np.linalg.norm(r_ - eye) for r_ in full])),
                  **{f"r{r}_fro": float(np.mean([np.linalg.norm(x.astype(np.float64) - eye) for x in low[r]])) for r in RS}}
        variants = {0: mdl_of(m, full)}  # r = 0 -> full-rank SO(d) polar factor (Variant A)
        variants.update({r: mdl_of(m, low[r]) for r in RS})
        variants_t = {0: mdl_of(m_t, full_t)}
        variants_t.update({r: mdl_of(m_t, low_t[r]) for r in RS})
        for r, mdl in variants.items():
            name = "hierA_fullrank" if r == 0 else "hier_lowrank"
            for setting, seed, a_c, y_c in sets:
                pre = precompute(h.w0, mdl, a_c, y_c)
                rows.append(row(setting, seed, name, dict(variant="A", C=C, gamma=g, tau=TAU, beta=0, r=r), *eval_pair(h.w0, mdl, pre, a_c, y_c, TAU, 0.0)))
            mt = variants_t[r]
            pre = precompute(htr.w0, mt, tv_a, tv_y)
            rows.append(row("anchor_val", 0, name, dict(variant="A", C=C, gamma=g, tau=TAU, beta=0, r=r), *eval_pair(htr.w0, mt, pre, tv_a, tv_y, TAU, 0.0)))
        print(f"gamma={g} done", flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "lowrank_results.csv", index=False)

    # ---- Overfit diagnostic: text-val gain vs audio-image gain (Flickr inductive, mean of 3 seeds) ----
    ind = df[df.setting == "flickr_inductive"]
    base_ai = ind[ind.method == "global_op"].avg_map.mean()
    tv = df[df.setting == "anchor_val"]
    base_tv = tv[tv.method == "global_op"].avg_map.iloc[0]
    lr = df[df.method.isin(["hier_lowrank", "hierA_fullrank"])]
    diag = []
    for (g, r), _ in lr.groupby(["gamma", "r"]):
        ai = ind[(ind.gamma == g) & (ind.r == r) & ind.method.isin(["hier_lowrank", "hierA_fullrank"])].avg_map.mean()
        t = tv[(tv.gamma == g) & (tv.r == r) & tv.method.isin(["hier_lowrank", "hierA_fullrank"])].avg_map.iloc[0]
        diag.append(dict(gamma=g, r=r, d_text_val_mrr=t - base_tv, d_audio_image_map=ai - base_ai))
    diag = pd.DataFrame(diag)
    print("baseline: Flickr-inductive avg mAP %.3f, text-val avg MRR %.2f" % (base_ai, base_tv))
    print("\nDelta vs Global OP (text-val MRR points vs Flickr-inductive mAP points):")
    print(diag.pivot(index="r", columns="gamma", values="d_text_val_mrr").round(2).to_string())
    print(diag.pivot(index="r", columns="gamma", values="d_audio_image_map").round(3).to_string())

    # ---- Best config + bootstrap ----
    lo = ind[ind.method == "hier_lowrank"].groupby(["gamma", "r"]).avg_map.mean().sort_values(ascending=False)
    best_g, best_r = lo.index[0]
    tvl = tv[tv.method == "hier_lowrank"].set_index(["gamma", "r"]).avg_map.sort_values(ascending=False)
    val_g, val_r = tvl.index[0]
    print(f"\nbest low-rank on Flickr inductive: gamma={best_g}, r={best_r}  avg mAP {lo.iloc[0]:.3f}")
    print(f"val-selected low-rank (text-val): gamma={val_g}, r={val_r}  (Flickr-inductive avg mAP {lo[(val_g, val_r)]:.3f})")
    fr = ind[ind.method == "hierA_fullrank"].groupby("gamma").avg_map.mean()
    print("full-rank (Variant A, SO(d) fixed) Flickr-inductive avg mAP by gamma:", fr.round(3).to_dict())

    summary = {"C": C, "tau": TAU, "frobenius": {str(k): v for k, v in fro.items()}, "bootstrap": []}
    for label, (g, r) in (("best_flickr", (best_g, best_r)), ("val_selected", (val_g, val_r))):
        low, full, _, m = lowrank_rotations(h, C, g, (r,))
        for setting, seed, a_c, y_c in sets:
            rb = baseline_ranks(h.w0, a_c, y_c)
            mdl_l, mdl_f = mdl_of(m, low[r]), mdl_of(m, full)
            rl = eval_pair(h.w0, mdl_l, precompute(h.w0, mdl_l, a_c, y_c), a_c, y_c, TAU, 0.0)
            rf = eval_pair(h.w0, mdl_f, precompute(h.w0, mdl_f, a_c, y_c), a_c, y_c, TAU, 0.0)
            for d, i in (("a2i", 0), ("i2a", 1)):
                for ref_name, ref in (("global_op", rb), ("variantA_fullrank", rf)):
                    bs = boot(1.0 / ref[i], 1.0 / rl[i], seed=seed)
                    summary["bootstrap"].append(dict(config=label, gamma=g, r=r, setting=setting, seed=seed, direction=d, vs=ref_name,
                                                     ref_map=float(np.mean(1.0 / ref[i]) * 100), lowrank_map=float(np.mean(1.0 / rl[i]) * 100), **bs))
    (OUT / "lowrank_bootstrap.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    bt = pd.DataFrame(summary["bootstrap"])
    cols = ["config", "setting", "seed", "direction", "vs", "ref_map", "lowrank_map", "delta_map", "ci_lo", "ci_hi", "p_two_sided", "p_one_sided"]
    print("\nBootstrap (best config):"); print(bt[bt.config == "best_flickr"][cols].round(3).to_string(index=False))
    print("\nBootstrap (val-selected):"); print(bt[bt.config == "val_selected"][cols].round(3).to_string(index=False))
    print("\nFrobenius ||R - I||_F (mean over clusters):")
    for g in GAMMAS:
        print(g, {k: round(v, 3) for k, v in fro[g].items() if k != "sizes"}, "sizes", fro[g]["sizes"])


if __name__ == "__main__":
    main()
