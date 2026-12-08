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
from src.procrustes_ablation import fit_orthogonal_procrustes, l2_normalize_rows

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "outputs" / "embeddings"
OUT_DIR = ROOT / "outputs" / "paper_metrics" / "icisn2027"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_std(ap: np.ndarray, n_boot: int = 1000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    n = len(ap)
    idx = rng.integers(0, n, size=(n_boot, n))
    return float(np.std(ap[idx].mean(axis=1) * 100.0, ddof=1))


def gap_l2(A: np.ndarray, B: np.ndarray) -> float:
    An = l2_normalize_rows(A)
    Bn = l2_normalize_rows(B)
    return float(np.linalg.norm(An.mean(axis=0) - Bn.mean(axis=0)))


def fit_ols(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    W, _, _, _ = np.linalg.lstsq(X.astype(np.float64), Y.astype(np.float64), rcond=None)
    return W.astype(np.float32)


def run_exp1_pca_sweep(datasets: list[tuple[str, np.ndarray, np.ndarray]], op_maps_c: dict[int, Any]) -> None:
    ks_all = [16, 32, 64, 96, 128, 192, 256, 384, 512]
    sweep_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for ds_name, Xa, Yi in datasets:
        Xa_c = Xa - Xa.mean(axis=0, keepdims=True)
        Yi_c = Yi - Yi.mean(axis=0, keepdims=True)
        res_cos: dict[int, dict[str, Any]] = {}
        res_csls: dict[int, dict[str, Any]] = {}

        for k in ks_all:
            vx, vy, w = op_maps_c[k]
            am = Xa_c @ w if k == 512 else Xa_c @ vx @ w
            it = Yi_c if k == 512 else Yi_c @ vy
            rcos = compute_ranks_and_ap(am, it, use_csls=False)
            rcsls = compute_ranks_and_ap(am, it, use_csls=True, k_csls=10)
            res_cos[k], res_csls[k] = rcos, rcsls

            for d in ("a2i", "i2a"):
                sweep_rows.append({
                    "dataset": ds_name, "direction": d.upper(), "k": k,
                    "cos_r1": round(rcos[f"{d}_r1"], 2), "cos_r5": round(rcos[f"{d}_r5"], 2),
                    "cos_map": round(rcos[f"{d}_map"], 2),
                    "cos_boot_std": round(bootstrap_std(rcos[f"ap_{d}"], seed=42), 3),
                    "cos_hub_skew": round(rcos[f"hub_skew_{d}"], 2),
                    "cos_max_hub": rcos[f"max_hub_{d}"],
                    "csls_r1": round(rcsls[f"{d}_r1"], 2), "csls_r5": round(rcsls[f"{d}_r5"], 2),
                    "csls_map": round(rcsls[f"{d}_map"], 2),
                    "csls_boot_std": round(bootstrap_std(rcsls[f"ap_{d}"], seed=42), 3),
                    "csls_hub_skew": round(rcsls[f"hub_skew_{d}"], 2),
                    "csls_max_hub": rcsls[f"max_hub_{d}"],
                })

        for d in ("a2i", "i2a"):
            best_k_cos = max([k for k in ks_all if k < 512], key=lambda k: res_cos[k][f"{d}_map"])
            best_k_csls = max([k for k in ks_all if k < 512], key=lambda k: res_csls[k][f"{d}_map"])
            pairs = [
                (f"Best_PCA_Cos(k={best_k_cos})_vs_Full512_Cos", res_cos[best_k_cos], res_cos[512]),
                (f"Best_PCA_Cos(k={best_k_cos})_vs_Full512_CSLS", res_cos[best_k_cos], res_csls[512]),
                ("PCA192_Cos_vs_Full512_Cos", res_cos[192], res_cos[512]),
                ("PCA192_Cos_vs_Full512_CSLS", res_cos[192], res_csls[512]),
                ("PCA192_CSLS_vs_Full512_CSLS", res_csls[192], res_csls[512]),
                (f"Best_PCA_CSLS(k={best_k_csls})_vs_Full512_CSLS", res_csls[best_k_csls], res_csls[512]),
            ]
            for label, rA, rB in pairs:
                apA, apB = rA[f"ap_{d}"], rB[f"ap_{d}"]
                test_rows.append({
                    "dataset": ds_name, "direction": d.upper(), "comparison": label,
                    "map_A": round(rA[f"{d}_map"], 2), "map_B": round(rB[f"{d}_map"], 2),
                    "diff_A_minus_B_pp": round(rA[f"{d}_map"] - rB[f"{d}_map"], 2),
                    "p_perm": paired_signflip_pvalue(apA, apB, n_perm=10000, seed=42),
                    "p_wilcoxon": wilcoxon_pvalue(apA, apB),
                })

    pd.DataFrame(sweep_rows).to_csv(OUT_DIR / "v2_pca_sweep_cos_vs_csls.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUT_DIR / "v2_pca_vs_csls_tests.csv", index=False)


def run_exp2_ablation(
    datasets: list[tuple[str, np.ndarray, np.ndarray]],
    mu_Xt: np.ndarray, mu_Yt: np.ndarray,
    op_maps_c: dict[int, Any], W_unc_512: np.ndarray,
    W_ols_c: np.ndarray, W_ols_u: np.ndarray,
) -> pd.DataFrame:
    _, _, W_cen_512 = op_maps_c[512]
    vx192, vy192, w192 = op_maps_c[192]
    rows: list[dict[str, Any]] = []

    for ds_name, Xa, Yi in datasets:
        mu_xa, mu_yi = Xa.mean(axis=0, keepdims=True), Yi.mean(axis=0, keepdims=True)
        Xa_c, Yi_c = Xa - mu_xa, Yi - mu_yi
        configs = [
            ("Full Model (Mod. Zero + 512-d OP + CSLS)", Xa_c @ W_cen_512, Yi_c, True),
            ("w/o Modality-Mean Centering (Uncentered + 512-d OP + CSLS)", Xa @ W_unc_512, Yi, True),
            ("w/o Modality-Mean Centering (Anchor-Mean + 512-d OP + CSLS)", (Xa - mu_Xt) @ W_cen_512 + mu_Yt, Yi, True),
            ("w/o Zero-Mean Origin (Re-add Target Centroid + 512-d OP + CSLS)", Xa_c @ W_cen_512 + mu_yi, Yi, True),
            ("w/o CSLS (Mod. Zero + 512-d OP + Cosine)", Xa_c @ W_cen_512, Yi_c, False),
            ("PCA-192 + Cosine (Mod. Zero + PCA-192 OP + Cosine)", Xa_c @ vx192 @ w192, Yi_c @ vy192, False),
            ("PCA-192 + CSLS (Mod. Zero + PCA-192 OP + CSLS)", Xa_c @ vx192 @ w192, Yi_c @ vy192, True),
            ("Unconstrained OLS (Mod. Zero + OLS + CSLS)", Xa_c @ W_ols_c, Yi_c, True),
            ("Naive OLS (Uncentered + OLS + Cosine)", Xa @ W_ols_u, Yi, False),
            ("Naive OP (Uncentered + 512-d OP + Cosine)", Xa @ W_unc_512, Yi, False),
        ]
        ref = compute_ranks_and_ap(configs[0][1], configs[0][2], use_csls=True, k_csls=10)
        for name, am, it, use_csls in configs:
            cur = compute_ranks_and_ap(am, it, use_csls=use_csls, k_csls=10)
            rows.append({
                "dataset": ds_name, "variant": name,
                "a2i_r1": round(cur["a2i_r1"], 2), "a2i_r5": round(cur["a2i_r5"], 2),
                "a2i_map": round(cur["a2i_map"], 2),
                "d_a2i_map_pp": round(cur["a2i_map"] - ref["a2i_map"], 2),
                "p_perm_a2i": paired_signflip_pvalue(ref["ap_a2i"], cur["ap_a2i"]),
                "p_wilcoxon_a2i": wilcoxon_pvalue(ref["ap_a2i"], cur["ap_a2i"]),
                "hub_skew_a2i": round(cur["hub_skew_a2i"], 2), "max_hub_a2i": cur["max_hub_a2i"],
                "i2a_r1": round(cur["i2a_r1"], 2), "i2a_r5": round(cur["i2a_r5"], 2),
                "i2a_map": round(cur["i2a_map"], 2),
                "d_i2a_map_pp": round(cur["i2a_map"] - ref["i2a_map"], 2),
                "p_perm_i2a": paired_signflip_pvalue(ref["ap_i2a"], cur["ap_i2a"]),
                "p_wilcoxon_i2a": wilcoxon_pvalue(ref["ap_i2a"], cur["ap_i2a"]),
                "hub_skew_i2a": round(cur["hub_skew_i2a"], 2), "max_hub_i2a": cur["max_hub_i2a"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v2_ablation_512d.csv", index=False)
    return df


def run_exp3_csls_sensitivity(
    datasets: list[tuple[str, np.ndarray, np.ndarray]], W_cen_512: np.ndarray, df_abl: pd.DataFrame
) -> None:
    rows: list[dict[str, Any]] = []
    for kc in [0, 5, 10, 20, 50]:
        for ds_name, Xa, Yi in datasets:
            Xa_c = Xa - Xa.mean(axis=0, keepdims=True)
            Yi_c = Yi - Yi.mean(axis=0, keepdims=True)
            r = compute_ranks_and_ap(Xa_c @ W_cen_512, Yi_c, use_csls=(kc > 0), k_csls=max(kc, 1))
            rows.append({
                "dataset": ds_name, "k_csls": kc,
                "a2i_r1": round(r["a2i_r1"], 2), "a2i_r5": round(r["a2i_r5"], 2), "a2i_map": round(r["a2i_map"], 2),
                "hub_skew_a2i": round(r["hub_skew_a2i"], 2), "max_hub_a2i": r["max_hub_a2i"],
                "i2a_r1": round(r["i2a_r1"], 2), "i2a_r5": round(r["i2a_r5"], 2), "i2a_map": round(r["i2a_map"], 2),
                "hub_skew_i2a": round(r["hub_skew_i2a"], 2), "max_hub_i2a": r["max_hub_i2a"],
            })
    df_csls = pd.DataFrame(rows)
    df_csls.to_csv(OUT_DIR / "v2_csls_sensitivity_512d.csv", index=False)

    for ds_name, _, _ in datasets:
        for kc, var_name in [
            (0, "w/o CSLS (Mod. Zero + 512-d OP + Cosine)"),
            (10, "Full Model (Mod. Zero + 512-d OP + CSLS)"),
        ]:
            r1 = df_csls[(df_csls["dataset"] == ds_name) & (df_csls["k_csls"] == kc)].iloc[0]
            r2 = df_abl[(df_abl["dataset"] == ds_name) & (df_abl["variant"] == var_name)].iloc[0]
            assert r1["hub_skew_a2i"] == r2["hub_skew_a2i"] and r1["hub_skew_i2a"] == r2["hub_skew_i2a"], (
                f"Skewness mismatch for {ds_name} K={kc}: {r1.to_dict()} vs {r2.to_dict()}"
            )


def run_exp4_calibration_and_cross_domain(
    Xa_flk: np.ndarray, Yi_flk: np.ndarray,
    Xa_ave: np.ndarray, Yi_ave: np.ndarray, ave_meta: pd.DataFrame,
    W_cen_512: np.ndarray, W_unc_512: np.ndarray,
) -> None:
    seeds = [42, 123, 2026, 7, 99]
    cal_sizes = [25, 50, 100, 250, 500, 1000]
    cal_rows: list[dict[str, Any]] = []
    diag_seeds: list[dict[str, Any]] = []
    pooled_ap: dict[str, list[np.ndarray]] = {"or": [], "n100": [], "n1000": [], "n100_cen_only": [], "or_cen_n100_csls": []}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(Xa_flk))
        cal_pool, test_idx = perm[:1000], perm[1000:]
        Xa_te, Yi_te = Xa_flk[test_idx], Yi_flk[test_idx]
        mu_xa_or, mu_yi_or = Xa_te.mean(0, keepdims=True), Yi_te.mean(0, keepdims=True)

        r_or = compute_ranks_and_ap((Xa_te - mu_xa_or) @ W_cen_512, Yi_te - mu_yi_or, use_csls=True, k_csls=10)
        cal_rows.append({
            "dataset": "Flickr-4000-Test", "regime": "Transductive_Oracle", "n_cal": 4000, "seed": seed,
            "a2i_r1": r_or["a2i_r1"], "a2i_r5": r_or["a2i_r5"], "a2i_map": r_or["a2i_map"],
            "i2a_r1": r_or["i2a_r1"], "i2a_r5": r_or["i2a_r5"], "i2a_map": r_or["i2a_map"],
        })
        r_un = compute_ranks_and_ap(Xa_te @ W_unc_512, Yi_te, use_csls=True, k_csls=10)
        cal_rows.append({
            "dataset": "Flickr-4000-Test", "regime": "Uncentered_CSLS", "n_cal": 0, "seed": seed,
            "a2i_r1": r_un["a2i_r1"], "a2i_r5": r_un["a2i_r5"], "a2i_map": r_un["a2i_map"],
            "i2a_r1": r_un["i2a_r1"], "i2a_r5": r_un["i2a_r5"], "i2a_map": r_un["i2a_map"],
        })

        pooled_ap["or"].append(r_or["ap_i2a"])
        seed_diag: dict[str, Any] = {"seed": seed, "oracle_i2a_map": round(r_or["i2a_map"], 4)}

        for n_cal in cal_sizes:
            sub = cal_pool[:n_cal]
            Xa_cal, Yi_cal = Xa_flk[sub], Yi_flk[sub]
            mu_xa_c, mu_yi_c = Xa_cal.mean(0, keepdims=True), Yi_cal.mean(0, keepdims=True)
            am_te, it_te = (Xa_te - mu_xa_c) @ W_cen_512, Yi_te - mu_yi_c
            in_a2i = compute_ranks_and_ap(am_te, it_te, use_csls=True, k_csls=10, audio_cal_mapped=(Xa_cal - mu_xa_c) @ W_cen_512)
            in_i2a = compute_ranks_and_ap(am_te, it_te, use_csls=True, k_csls=10, image_cal_target=Yi_cal - mu_yi_c)
            cal_rows.append({
                "dataset": "Flickr-4000-Test", "regime": "Inductive_Cal", "n_cal": n_cal, "seed": seed,
                "a2i_r1": in_a2i["a2i_r1"], "a2i_r5": in_a2i["a2i_r5"], "a2i_map": in_a2i["a2i_map"],
                "i2a_r1": in_i2a["i2a_r1"], "i2a_r5": in_i2a["i2a_r5"], "i2a_map": in_i2a["i2a_map"],
            })
            if n_cal == 100:
                r_cen_only = compute_ranks_and_ap(am_te, it_te, use_csls=True, k_csls=10)
                r_or_ind_csls = compute_ranks_and_ap(
                    (Xa_te - mu_xa_or) @ W_cen_512, Yi_te - mu_yi_or, use_csls=True, k_csls=10,
                    image_cal_target=Yi_cal - mu_yi_or,
                )
                pooled_ap["n100"].append(in_i2a["ap_i2a"])
                pooled_ap["n100_cen_only"].append(r_cen_only["ap_i2a"])
                pooled_ap["or_cen_n100_csls"].append(r_or_ind_csls["ap_i2a"])
                seed_diag["n100_strict_i2a_map"] = round(in_i2a["i2a_map"], 4)
                seed_diag["n100_centroids_only_testcsls_i2a_map"] = round(r_cen_only["i2a_map"], 4)
                seed_diag["oracle_centroids_n100csls_i2a_map"] = round(r_or_ind_csls["i2a_map"], 4)
            elif n_cal == 1000:
                pooled_ap["n1000"].append(in_i2a["ap_i2a"])
                seed_diag["n1000_strict_i2a_map"] = round(in_i2a["i2a_map"], 4)
        diag_seeds.append(seed_diag)

    tr_mask = ave_meta["split"].to_numpy() == "train"
    te_mask = ave_meta["split"].to_numpy() == "test"
    Xa_ave_tr, Yi_ave_tr = Xa_ave[tr_mask], Yi_ave[tr_mask]
    Xa_ave_te, Yi_ave_te = Xa_ave[te_mask], Yi_ave[te_mask]
    mu_xa_atr, mu_yi_atr = Xa_ave_tr.mean(0, keepdims=True), Yi_ave_tr.mean(0, keepdims=True)
    mu_xa_ate, mu_yi_ate = Xa_ave_te.mean(0, keepdims=True), Yi_ave_te.mean(0, keepdims=True)

    ave_ind_a2i = compute_ranks_and_ap(
        (Xa_ave_te - mu_xa_atr) @ W_cen_512, Yi_ave_te - mu_yi_atr, use_csls=True, k_csls=10,
        audio_cal_mapped=(Xa_ave_tr - mu_xa_atr) @ W_cen_512,
    )
    ave_ind_i2a = compute_ranks_and_ap(
        (Xa_ave_te - mu_xa_atr) @ W_cen_512, Yi_ave_te - mu_yi_atr, use_csls=True, k_csls=10,
        image_cal_target=Yi_ave_tr - mu_yi_atr,
    )
    ave_orc = compute_ranks_and_ap((Xa_ave_te - mu_xa_ate) @ W_cen_512, Yi_ave_te - mu_yi_ate, use_csls=True, k_csls=10)
    cal_rows.extend([
        {"dataset": "AVE-394-OfficialTest", "regime": "Inductive_TrainCal_3312", "n_cal": int(tr_mask.sum()), "seed": 0,
         "a2i_r1": ave_ind_a2i["a2i_r1"], "a2i_r5": ave_ind_a2i["a2i_r5"], "a2i_map": ave_ind_a2i["a2i_map"],
         "i2a_r1": ave_ind_i2a["i2a_r1"], "i2a_r5": ave_ind_i2a["i2a_r5"], "i2a_map": ave_ind_i2a["i2a_map"]},
        {"dataset": "AVE-394-OfficialTest", "regime": "Transductive_Oracle_394", "n_cal": int(te_mask.sum()), "seed": 0,
         "a2i_r1": ave_orc["a2i_r1"], "a2i_r5": ave_orc["a2i_r5"], "a2i_map": ave_orc["a2i_map"],
         "i2a_r1": ave_orc["i2a_r1"], "i2a_r5": ave_orc["i2a_r5"], "i2a_map": ave_orc["i2a_map"]},
    ])

    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(OUT_DIR / "v2_calibration_512d_raw.csv", index=False)
    df_cal_sum = df_cal.groupby(["dataset", "regime", "n_cal"], as_index=False).agg(
        a2i_r1_mean=("a2i_r1", "mean"), a2i_r1_std=("a2i_r1", "std"),
        a2i_map_mean=("a2i_map", "mean"), a2i_map_std=("a2i_map", "std"),
        i2a_r1_mean=("i2a_r1", "mean"), i2a_r1_std=("i2a_r1", "std"),
        i2a_map_mean=("i2a_map", "mean"), i2a_map_std=("i2a_map", "std"),
    )
    df_cal_sum.to_csv(OUT_DIR / "v2_calibration_512d_summary.csv", index=False)

    # Diagnostic JSON for N_cal=100 I2A
    p_or = np.concatenate(pooled_ap["or"])
    p_100 = np.concatenate(pooled_ap["n100"])
    p_1000 = np.concatenate(pooled_ap["n1000"])
    p_100_co = np.concatenate(pooled_ap["n100_cen_only"])
    p_or_100c = np.concatenate(pooled_ap["or_cen_n100_csls"])
    s_or = np.array([d["oracle_i2a_map"] for d in diag_seeds])
    s_100 = np.array([d["n100_strict_i2a_map"] for d in diag_seeds])
    s_1000 = np.array([d["n1000_strict_i2a_map"] for d in diag_seeds])
    diag_out = {
        "per_seed": diag_seeds,
        "means": {
            "oracle": round(float(s_or.mean()), 4),
            "n100_strict": round(float(s_100.mean()), 4),
            "n1000_strict": round(float(s_1000.mean()), 4),
            "n100_centroids_only_testcsls": round(float(np.mean([d["n100_centroids_only_testcsls_i2a_map"] for d in diag_seeds])), 4),
            "oracle_centroids_n100csls": round(float(np.mean([d["oracle_centroids_n100csls_i2a_map"] for d in diag_seeds])), 4),
        },
        "paired_tests": {
            "n100_vs_oracle_5seed_perm": paired_signflip_pvalue(s_100, s_or, n_perm=10000, seed=42),
            "n100_vs_n1000_5seed_perm": paired_signflip_pvalue(s_100, s_1000, n_perm=10000, seed=42),
            "n100_vs_oracle_pooled20k_perm": paired_signflip_pvalue(p_100, p_or, n_perm=10000, seed=42),
            "n100_vs_oracle_pooled20k_wilcoxon": wilcoxon_pvalue(p_100, p_or),
            "n100_vs_n1000_pooled20k_perm": paired_signflip_pvalue(p_100, p_1000, n_perm=10000, seed=42),
            "n100_vs_n1000_pooled20k_wilcoxon": wilcoxon_pvalue(p_100, p_1000),
            "n100_cen_only_vs_oracle_pooled20k_perm": paired_signflip_pvalue(p_100_co, p_or, n_perm=10000, seed=42),
            "oracle_cen_n100csls_vs_oracle_pooled20k_perm": paired_signflip_pvalue(p_or_100c, p_or, n_perm=10000, seed=42),
        },
    }
    (OUT_DIR / "v2_ncal100_i2a_investigation.json").write_text(json.dumps(diag_out, indent=2), encoding="utf-8")

    # Cross-Domain Calibration (512-d OP)
    def eval_cd(Xa_t: np.ndarray, Yi_t: np.ndarray, Xa_c: np.ndarray | None, Yi_c: np.ndarray | None, use_cal_csls: bool) -> dict[str, Any]:
        if Xa_c is None or Yi_c is None:
            am, it = Xa_t @ W_unc_512, Yi_t
            ra = compute_ranks_and_ap(am, it, use_csls=True, k_csls=10)
            ri = ra
        else:
            mx, my = Xa_c.mean(0, keepdims=True), Yi_c.mean(0, keepdims=True)
            am, it = (Xa_t - mx) @ W_cen_512, Yi_t - my
            if use_cal_csls:
                ra = compute_ranks_and_ap(am, it, use_csls=True, k_csls=10, audio_cal_mapped=(Xa_c - mx) @ W_cen_512)
                ri = compute_ranks_and_ap(am, it, use_csls=True, k_csls=10, image_cal_target=Yi_c - my)
            else:
                ra = compute_ranks_and_ap(am, it, use_csls=True, k_csls=10)
                ri = ra
        return {
            "a2i_r1": round(ra["a2i_r1"], 2), "a2i_r5": round(ra["a2i_r5"], 2), "a2i_map": round(ra["a2i_map"], 2),
            "i2a_r1": round(ri["i2a_r1"], 2), "i2a_r5": round(ri["i2a_r5"], 2), "i2a_map": round(ri["i2a_map"], 2),
            "gap_l2_512": round(gap_l2(am, it), 4), "ap_a2i": ra["ap_a2i"], "ap_i2a": ri["ap_i2a"],
        }

    cd_rows: list[dict[str, Any]] = []
    cd_configs = [
        ("Flickr-5k", Xa_flk, Yi_flk, [
            ("Uncentered (CSLS)", None, None, False),
            ("Cross-Domain Cal (AVE-4097, Centroids Only)", Xa_ave, Yi_ave, False),
            ("Cross-Domain Cal (AVE-4097, Strict Inductive)", Xa_ave, Yi_ave, True),
            ("Transductive Oracle (Flickr-5k)", Xa_flk, Yi_flk, False),
        ]),
        ("AVE-4097", Xa_ave, Yi_ave, [
            ("Uncentered (CSLS)", None, None, False),
            ("Cross-Domain Cal (Flickr-5k, Centroids Only)", Xa_flk, Yi_flk, False),
            ("Cross-Domain Cal (Flickr-5k, Strict Inductive)", Xa_flk, Yi_flk, True),
            ("Transductive Oracle (AVE-4097)", Xa_ave, Yi_ave, False),
        ]),
        ("AVE-394", Xa_ave_te, Yi_ave_te, [
            ("Uncentered (CSLS)", None, None, False),
            ("Cross-Domain Cal (Flickr-5k, Centroids Only)", Xa_flk, Yi_flk, False),
            ("Cross-Domain Cal (Flickr-5k, Strict Inductive)", Xa_flk, Yi_flk, True),
            ("In-Domain Cal (AVE-Train 3312, Strict Inductive)", Xa_ave_tr, Yi_ave_tr, True),
            ("Transductive Oracle (AVE-394)", Xa_ave_te, Yi_ave_te, False),
        ]),
    ]
    for tname, Xa_t, Yi_t, regs in cd_configs:
        res_map = {rname: eval_cd(Xa_t, Yi_t, xc, yc, ucc) for rname, xc, yc, ucc in regs}
        unc = res_map["Uncentered (CSLS)"]
        orc = res_map[[k for k in res_map if "Oracle" in k][0]]
        for rname, r in res_map.items():
            cd_rows.append({
                "test_dataset": tname, "regime": rname,
                "a2i_r1": r["a2i_r1"], "a2i_r5": r["a2i_r5"], "a2i_map": r["a2i_map"],
                "i2a_r1": r["i2a_r1"], "i2a_r5": r["i2a_r5"], "i2a_map": r["i2a_map"],
                "gap_l2_512": r["gap_l2_512"],
                "p_perm_vs_unc_a2i": paired_signflip_pvalue(r["ap_a2i"], unc["ap_a2i"]),
                "p_wil_vs_unc_a2i": wilcoxon_pvalue(r["ap_a2i"], unc["ap_a2i"]),
                "p_perm_vs_unc_i2a": paired_signflip_pvalue(r["ap_i2a"], unc["ap_i2a"]),
                "p_wil_vs_unc_i2a": wilcoxon_pvalue(r["ap_i2a"], unc["ap_i2a"]),
                "p_perm_vs_orc_a2i": paired_signflip_pvalue(r["ap_a2i"], orc["ap_a2i"]),
                "p_wil_vs_orc_a2i": wilcoxon_pvalue(r["ap_a2i"], orc["ap_a2i"]),
                "p_perm_vs_orc_i2a": paired_signflip_pvalue(r["ap_i2a"], orc["ap_i2a"]),
                "p_wil_vs_orc_i2a": wilcoxon_pvalue(r["ap_i2a"], orc["ap_i2a"]),
            })
    pd.DataFrame(cd_rows).to_csv(OUT_DIR / "v2_cross_domain_512d.csv", index=False)


def main() -> None:
    anc = np.load(EMB_DIR / "anchor_embeddings.npz")
    flk = np.load(EMB_DIR / "flickr_embeddings.npz")
    ave = np.load(EMB_DIR / "ave_embeddings.npz")
    ave_meta = pd.read_csv(EMB_DIR / "ave_meta.csv")

    Xt, Yt = anc["X_text"], anc["Y_text"]
    Xa_flk, Yi_flk = flk["X_audio"], flk["Y_image"]
    Xa_ave, Yi_ave = ave["X_audio_full"], ave["Y_image_mean5"]

    mu_Xt, mu_Yt = Xt.mean(0, keepdims=True), Yt.mean(0, keepdims=True)
    Xt_c, Yt_c = Xt - mu_Xt, Yt - mu_Yt

    _, _, Vxt_c = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt_c = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_c, Vy_c = Vxt_c.T.astype(np.float32), Vyt_c.T.astype(np.float32)

    W_cen_512 = fit_orthogonal_procrustes(Xt_c, Yt_c)
    W_unc_512 = fit_orthogonal_procrustes(Xt, Yt)
    W_ols_c = fit_ols(Xt_c, Yt_c)
    W_ols_u = fit_ols(Xt, Yt)

    op_maps_c: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in [16, 32, 64, 96, 128, 192, 256, 384, 512]:
        if k == 512:
            op_maps_c[512] = (np.eye(512, dtype=np.float32), np.eye(512, dtype=np.float32), W_cen_512)
        else:
            vx, vy = Vx_c[:, :k], Vy_c[:, :k]
            op_maps_c[k] = (vx, vy, fit_orthogonal_procrustes(Xt_c @ vx, Yt_c @ vy))

    datasets = [("Flickr-5000", Xa_flk, Yi_flk), ("AVE-4097", Xa_ave, Yi_ave)]
    print("[v2] Running Exp 1: PCA sweep Cosine vs CSLS...")
    run_exp1_pca_sweep(datasets, op_maps_c)
    print("[v2] Running Exp 2: 512-d Ablation + OLS...")
    df_abl = run_exp2_ablation(datasets, mu_Xt, mu_Yt, op_maps_c, W_unc_512, W_ols_c, W_ols_u)
    print("[v2] Running Exp 3: 512-d CSLS sensitivity + skewness cross-check...")
    run_exp3_csls_sensitivity(datasets, W_cen_512, df_abl)
    print("[v2] Running Exp 4: 512-d Calibration sweep + N_cal=100 diag + Cross-domain...")
    run_exp4_calibration_and_cross_domain(Xa_flk, Yi_flk, Xa_ave, Yi_ave, ave_meta, W_cen_512, W_unc_512)
    print("[v2] All done! Saved to", OUT_DIR)


if __name__ == "__main__":
    main()

