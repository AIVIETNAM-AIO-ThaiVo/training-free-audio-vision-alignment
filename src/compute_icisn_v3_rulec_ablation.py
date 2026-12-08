"""Compute v3 Cosine calibration, cross-domain, and full one-factor ablation for Rule-C (k_A2I=409, k_I2A=431)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.compute_icisn_metrics import (
    compute_ranks_and_ap,
    paired_signflip_pvalue,
    wilcoxon_pvalue,
)
from src.compute_icisn_v3_cosine import apply_map, fit_pca_op_map, gap_l2
from src.procrustes_ablation import fit_orthogonal_procrustes

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "outputs" / "embeddings"
OUT_DIR = ROOT / "outputs" / "paper_metrics" / "icisn2027"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K_A2I = 409
K_I2A = 431


def main() -> None:
    # Load embeddings
    t_data = np.load(EMB_DIR / "anchor_embeddings.npz")
    Xt = t_data["X_text"].astype(np.float32)
    Yt = t_data["Y_text"].astype(np.float32)

    f_data = np.load(EMB_DIR / "flickr_embeddings.npz")
    Xa_flk = f_data["X_audio"].astype(np.float32)
    Yi_flk = f_data["Y_image"].astype(np.float32)

    a_data = np.load(EMB_DIR / "ave_embeddings.npz")
    Xa_ave = a_data["X_audio_full"].astype(np.float32)
    Yi_ave = a_data["Y_image_mean5"].astype(np.float32)
    ave_meta = pd.read_csv(EMB_DIR / "ave_meta.csv")

    mu_Xt, mu_Yt = Xt.mean(0, keepdims=True), Yt.mean(0, keepdims=True)
    Xt_c, Yt_c = Xt - mu_Xt, Yt - mu_Yt

    _, _, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_c, Vy_c = Vxt.T.astype(np.float32), Vyt.T.astype(np.float32)

    W_unc_512 = fit_orthogonal_procrustes(Xt, Yt)
    op_maps_c = {
        512: fit_pca_op_map(Xt_c, Yt_c, Vx_c, Vy_c, 512),
        K_A2I: fit_pca_op_map(Xt_c, Yt_c, Vx_c, Vy_c, K_A2I),
        K_I2A: fit_pca_op_map(Xt_c, Yt_c, Vx_c, Vy_c, K_I2A),
    }
    # OLS on centered anchors (ridge 1e-6 for numerical stability)
    W_ols_c = np.linalg.lstsq(Xt_c.astype(np.float64), Yt_c.astype(np.float64), rcond=None)[0].astype(np.float32)

    # ------------------------------------------------------------------
    # 1. Flickr-4k Calibration (5 seeds) for Rule-C (409, 431) including Cross-Domain AVE
    # ------------------------------------------------------------------
    print("[v3-RuleC] 1. Computing Flickr-4k 5-seed Cosine calibration (incl. cross-domain)...")
    seeds = [42, 123, 2026, 7, 99]
    cal_sizes = [25, 50, 100, 250, 500, 1000]
    mu_xa_ave, mu_yi_ave = Xa_ave.mean(0, keepdims=True), Yi_ave.mean(0, keepdims=True)

    def eval_rulec(Xa_te: np.ndarray, Yi_te: np.ndarray, mx: np.ndarray | None, my: np.ndarray | None) -> dict[str, Any]:
        if mx is None or my is None:
            am_a, it_a = Xa_te @ W_unc_512, Yi_te
            am_i, it_i = am_a, it_a
        else:
            Xa_c, Yi_c = Xa_te - mx, Yi_te - my
            am_a, it_a = apply_map(Xa_c, Yi_c, op_maps_c[K_A2I], K_A2I)
            am_i, it_i = apply_map(Xa_c, Yi_c, op_maps_c[K_I2A], K_I2A)
        ra = compute_ranks_and_ap(am_a, it_a, use_csls=False)
        ri = ra if mx is None else compute_ranks_and_ap(am_i, it_i, use_csls=False)
        return {
            "a2i_r1": ra["a2i_r1"], "a2i_r5": ra["a2i_r5"], "a2i_map": ra["a2i_map"],
            "a2i_skew": ra["hub_skew_a2i"], "a2i_gap_l2": gap_l2(am_a, it_a),
            "i2a_r1": ri["i2a_r1"], "i2a_r5": ri["i2a_r5"], "i2a_map": ri["i2a_map"],
            "i2a_skew": ri["hub_skew_i2a"], "i2a_gap_l2": gap_l2(am_i, it_i),
            "ap_a2i": ra["ap_a2i"], "ap_i2a": ri["ap_i2a"],
        }

    raw_rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(Xa_flk))
        cal_pool, test_idx = perm[:1000], perm[1000:]
        Xa_te, Yi_te = Xa_flk[test_idx], Yi_flk[test_idx]
        mu_xa_or, mu_yi_or = Xa_te.mean(0, keepdims=True), Yi_te.mean(0, keepdims=True)

        for regime, n_cal, mx, my in [
            ("Uncentered_Cosine", 0, None, None),
            ("CrossDomain_AVE_Cosine", 4097, mu_xa_ave, mu_yi_ave),
            ("Transductive_Oracle_Cosine", 4000, mu_xa_or, mu_yi_or),
        ]:
            r = eval_rulec(Xa_te, Yi_te, mx, my)
            raw_rows.append({
                "config": "RuleC_Roll16_409_431", "k_a2i": K_A2I, "k_i2a": K_I2A,
                "dataset": "Flickr-4000-Test", "regime": regime, "n_cal": n_cal, "seed": seed,
                **{k: v for k, v in r.items() if not k.startswith("ap_")},
            })
        for n_cal in cal_sizes:
            sub = cal_pool[:n_cal]
            mx, my = Xa_flk[sub].mean(0, keepdims=True), Yi_flk[sub].mean(0, keepdims=True)
            r = eval_rulec(Xa_te, Yi_te, mx, my)
            raw_rows.append({
                "config": "RuleC_Roll16_409_431", "k_a2i": K_A2I, "k_i2a": K_I2A,
                "dataset": "Flickr-4000-Test", "regime": "Inductive_Cal_Cosine", "n_cal": n_cal, "seed": seed,
                **{k: v for k, v in r.items() if not k.startswith("ap_")},
            })

    df_raw = pd.DataFrame(raw_rows)
    df_sum = df_raw.groupby(["config", "k_a2i", "k_i2a", "dataset", "regime", "n_cal"], as_index=False).agg(
        a2i_r1_mean=("a2i_r1", "mean"), a2i_r1_std=("a2i_r1", "std"),
        a2i_r5_mean=("a2i_r5", "mean"), a2i_r5_std=("a2i_r5", "std"),
        a2i_map_mean=("a2i_map", "mean"), a2i_map_std=("a2i_map", "std"),
        a2i_gap_l2_mean=("a2i_gap_l2", "mean"), a2i_gap_l2_std=("a2i_gap_l2", "std"),
        a2i_skew_mean=("a2i_skew", "mean"), a2i_skew_std=("a2i_skew", "std"),
        i2a_r1_mean=("i2a_r1", "mean"), i2a_r1_std=("i2a_r1", "std"),
        i2a_r5_mean=("i2a_r5", "mean"), i2a_r5_std=("i2a_r5", "std"),
        i2a_map_mean=("i2a_map", "mean"), i2a_map_std=("i2a_map", "std"),
        i2a_gap_l2_mean=("i2a_gap_l2", "mean"), i2a_gap_l2_std=("i2a_gap_l2", "std"),
        i2a_skew_mean=("i2a_skew", "mean"), i2a_skew_std=("i2a_skew", "std"),
    )
    df_sum.to_csv(OUT_DIR / "v3_rulec_calibration_cosine.csv", index=False)

    # ------------------------------------------------------------------
    # 2. AVE-394 Inductive & Cross-Domain for Rule-C (409, 431)
    # ------------------------------------------------------------------
    print("[v3-RuleC] 2. Computing AVE-394 inductive & cross-domain...")
    ave_tr_mask = (ave_meta["split"] == "train").to_numpy()
    ave_te_mask = (ave_meta["split"] == "test").to_numpy()
    Xa_ave_tr, Yi_ave_tr = Xa_ave[ave_tr_mask], Yi_ave[ave_tr_mask]
    Xa_ave_te, Yi_ave_te = Xa_ave[ave_te_mask], Yi_ave[ave_te_mask]

    def fmt_entry(r: dict[str, Any], ru: dict[str, Any], ro: dict[str, Any]) -> dict[str, Any]:
        return {
            "a2i_r1": round(r["a2i_r1"], 2), "a2i_r5": round(r["a2i_r5"], 2), "a2i_map": round(r["a2i_map"], 2),
            "a2i_gap_l2": round(r["a2i_gap_l2"], 4), "a2i_skew": round(r["a2i_skew"], 2),
            "p_perm_vs_unc_a2i": paired_signflip_pvalue(r["ap_a2i"], ru["ap_a2i"], 10000, 42),
            "p_perm_vs_orc_a2i": paired_signflip_pvalue(r["ap_a2i"], ro["ap_a2i"], 10000, 42),
            "i2a_r1": round(r["i2a_r1"], 2), "i2a_r5": round(r["i2a_r5"], 2), "i2a_map": round(r["i2a_map"], 2),
            "i2a_gap_l2": round(r["i2a_gap_l2"], 4), "i2a_skew": round(r["i2a_skew"], 2),
            "p_perm_vs_unc_i2a": paired_signflip_pvalue(r["ap_i2a"], ru["ap_i2a"], 10000, 42),
            "p_perm_vs_orc_i2a": paired_signflip_pvalue(r["ap_i2a"], ro["ap_i2a"], 10000, 42),
        }

    r_unc = eval_rulec(Xa_ave_te, Yi_ave_te, None, None)
    r_ind = eval_rulec(Xa_ave_te, Yi_ave_te, Xa_ave_tr.mean(0, keepdims=True), Yi_ave_tr.mean(0, keepdims=True))
    r_orc = eval_rulec(Xa_ave_te, Yi_ave_te, Xa_ave_te.mean(0, keepdims=True), Yi_ave_te.mean(0, keepdims=True))

    cd_out: dict[str, Any] = {
        "k_a2i": K_A2I, "k_i2a": K_I2A,
        "ave394_inductive": {
            "Uncentered_Cosine": fmt_entry(r_unc, r_unc, r_orc),
            "Inductive_AVE_Train3312_Cosine": fmt_entry(r_ind, r_unc, r_orc),
            "Transductive_Oracle_AVE394_Cosine": fmt_entry(r_orc, r_unc, r_orc),
        },
        "cross_domain": {},
    }
    for tgt_name, Xt_ev, Yt_ev, cal_name, Xc_cal, Yc_cal in [
        ("Flickr-5k", Xa_flk, Yi_flk, "AVE-4097", Xa_ave, Yi_ave),
        ("AVE-4097", Xa_ave, Yi_ave, "Flickr-5k", Xa_flk, Yi_flk),
    ]:
        ru = eval_rulec(Xt_ev, Yt_ev, None, None)
        rcd = eval_rulec(Xt_ev, Yt_ev, Xc_cal.mean(0, keepdims=True), Yc_cal.mean(0, keepdims=True))
        ro = eval_rulec(Xt_ev, Yt_ev, Xt_ev.mean(0, keepdims=True), Yt_ev.mean(0, keepdims=True))
        cd_out["cross_domain"][f"{cal_name}_to_{tgt_name}"] = {
            "Uncentered_Cosine": fmt_entry(ru, ru, ro),
            "CrossDomain_Cal_Cosine": fmt_entry(rcd, ru, ro),
            "Transductive_Oracle_Cosine": fmt_entry(ro, ru, ro),
        }
    (OUT_DIR / "v3_rulec_cross_domain_cosine.json").write_text(json.dumps(cd_out, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. Full One-Factor Cosine Ablation Table on Flickr-5k and AVE-4097
    # ------------------------------------------------------------------
    print("[v3-RuleC] 3. Computing full one-factor Cosine ablation study...")
    ablation_rows = []
    for ds_name, Xa, Yi in [("Flickr-5000", Xa_flk, Yi_flk), ("AVE-4097", Xa_ave, Yi_ave)]:
        mu_xa, mu_yi = Xa.mean(0, keepdims=True), Yi.mean(0, keepdims=True)
        Xa_c, Yi_c = Xa - mu_xa, Yi - mu_yi

        # Full Model: Mod. Zero + Dir. PCA (409/431) + Cosine
        am_a, it_a = apply_map(Xa_c, Yi_c, op_maps_c[K_A2I], K_A2I)
        am_i, it_i = apply_map(Xa_c, Yi_c, op_maps_c[K_I2A], K_I2A)
        ra_full = compute_ranks_and_ap(am_a, it_a, use_csls=False)
        ri_full = compute_ranks_and_ap(am_i, it_i, use_csls=False)

        # w/o PCA (512-d OP + Cosine)
        am_512, it_512 = apply_map(Xa_c, Yi_c, op_maps_c[512], 512)
        r_512 = compute_ranks_and_ap(am_512, it_512, use_csls=False)

        # w/o Zero-Mean Origin (Re-add Target Centroid mu_yi to both mapped audio & image in 512-d / projected space)
        # Re-add projected target centroid in k-d PCA space
        Vx_a, Vy_a, W_a = op_maps_c[K_A2I]
        Vx_i, Vy_i, W_i = op_maps_c[K_I2A]
        am_a_readd = (Xa_c @ Vx_a) @ W_a + (mu_yi @ Vy_a)
        it_a_readd = (Yi_c @ Vy_a) + (mu_yi @ Vy_a)
        am_i_readd = (Xa_c @ Vx_i) @ W_i + (mu_yi @ Vy_i)
        it_i_readd = (Yi_c @ Vy_i) + (mu_yi @ Vy_i)
        ra_readd = compute_ranks_and_ap(am_a_readd, it_a_readd, use_csls=False)
        ri_readd = compute_ranks_and_ap(am_i_readd, it_i_readd, use_csls=False)

        # w/o Modality-Mean Centering (Anchor-Mean centering instead of modality mean)
        Xa_anc, Yi_anc = Xa - mu_Xt, Yi - mu_Yt
        am_a_anc, it_a_anc = apply_map(Xa_anc, Yi_anc, op_maps_c[K_A2I], K_A2I)
        am_i_anc, it_i_anc = apply_map(Xa_anc, Yi_anc, op_maps_c[K_I2A], K_I2A)
        ra_anc = compute_ranks_and_ap(am_a_anc, it_a_anc, use_csls=False)
        ri_anc = compute_ranks_and_ap(am_i_anc, it_i_anc, use_csls=False)

        # w/o Modality-Mean Centering (Uncentered / Naive OP)
        r_naive = compute_ranks_and_ap(Xa @ W_unc_512, Yi, use_csls=False)

        # w/o Orthogonality (Mod. Zero + Unconstrained OLS + Cosine)
        r_ols = compute_ranks_and_ap(Xa_c @ W_ols_c, Yi_c, use_csls=False)

        variants = [
            ("Full Model (Mod. Zero + Dir. PCA 409/431 + Cos)", ra_full, ri_full),
            ("w/o PCA Truncation (Mod. Zero + 512-d OP + Cos)", r_512, r_512),
            ("w/o Zero-Mean Origin (Re-add Target Centroid)", ra_readd, ri_readd),
            ("w/o Modality-Mean Centering (Anchor-Mean)", ra_anc, ri_anc),
            ("w/o Centering & PCA (Naive OP, Uncentered)", r_naive, r_naive),
            ("w/o Orthogonality (Mod. Zero + OLS + Cos)", r_ols, r_ols),
        ]
        for vname, ra, ri in variants:
            ablation_rows.append({
                "dataset": ds_name,
                "variant": vname,
                "a2i_r1": round(ra["a2i_r1"], 2),
                "a2i_r5": round(ra["a2i_r5"], 2),
                "a2i_map": round(ra["a2i_map"], 2),
                "d_a2i_map_pp": round(ra["a2i_map"] - ra_full["a2i_map"], 2),
                "p_perm_a2i": paired_signflip_pvalue(ra["ap_a2i"], ra_full["ap_a2i"], 10000, 42),
                "p_wilcoxon_a2i": wilcoxon_pvalue(ra["ap_a2i"], ra_full["ap_a2i"]),
                "hub_skew_a2i": round(ra["hub_skew_a2i"], 2),
                "max_hub_a2i": ra["max_hub_a2i"],
                "i2a_r1": round(ri["i2a_r1"], 2),
                "i2a_r5": round(ri["i2a_r5"], 2),
                "i2a_map": round(ri["i2a_map"], 2),
                "d_i2a_map_pp": round(ri["i2a_map"] - ri_full["i2a_map"], 2),
                "p_perm_i2a": paired_signflip_pvalue(ri["ap_i2a"], ri_full["ap_i2a"], 10000, 42),
                "p_wilcoxon_i2a": wilcoxon_pvalue(ri["ap_i2a"], ri_full["ap_i2a"]),
                "hub_skew_i2a": round(ri["hub_skew_i2a"], 2),
                "max_hub_i2a": ri["max_hub_i2a"],
            })

    df_ab = pd.DataFrame(ablation_rows)
    df_ab.to_csv(OUT_DIR / "v3_ablation_cosine.csv", index=False)
    print("\n=== v3 Cosine Ablation ===")
    print(df_ab[["dataset", "variant", "a2i_map", "d_a2i_map_pp", "p_perm_a2i", "hub_skew_a2i", "i2a_map", "d_i2a_map_pp", "p_perm_i2a", "hub_skew_i2a"]].to_string(index=False))
    print("\n=== v3 Rule-C Flickr-4k Calibration ===")
    print(df_sum[["regime", "n_cal", "a2i_map_mean", "a2i_map_std", "a2i_gap_l2_mean", "i2a_map_mean", "i2a_map_std"]].to_string(index=False))
    print("\n=== v3 Rule-C AVE-394 & Cross-Domain ===")
    print(json.dumps(cd_out, indent=2))


if __name__ == "__main__":
    main()
