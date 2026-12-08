from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.compute_icisn_metrics import compute_ranks_and_ap, paired_signflip_pvalue
from src.procrustes_ablation import fit_orthogonal_procrustes, l2_normalize_rows

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "outputs" / "embeddings"
OUT_DIR = ROOT / "outputs" / "paper_metrics" / "icisn2027"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def gap_l2(A: np.ndarray, B: np.ndarray) -> float:
    An = l2_normalize_rows(A)
    Bn = l2_normalize_rows(B)
    return float(np.linalg.norm(An.mean(axis=0) - Bn.mean(axis=0)))


def bootstrap_std(ap: np.ndarray, n_boot: int = 1000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    n = len(ap)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = ap[idx].mean(axis=1) * 100.0
    return float(np.std(means, ddof=1))


def main() -> None:
    anc = np.load(EMB_DIR / "anchor_embeddings.npz")
    flk = np.load(EMB_DIR / "flickr_embeddings.npz")
    ave = np.load(EMB_DIR / "ave_embeddings.npz")
    ave_meta = pd.read_csv(EMB_DIR / "ave_meta.csv")

    Xt, Yt = anc["X_text"], anc["Y_text"]
    Xa_flk, Yi_flk = flk["X_audio"], flk["Y_image"]
    Xa_ave, Yi_ave = ave["X_audio_full"], ave["Y_image_mean5"]

    tr_mask = ave_meta["split"].to_numpy() == "train"
    te_mask = ave_meta["split"].to_numpy() == "test"
    Xa_ave_tr, Yi_ave_tr = Xa_ave[tr_mask], Yi_ave[tr_mask]
    Xa_ave_te, Yi_ave_te = Xa_ave[te_mask], Yi_ave[te_mask]

    mu_Xt = Xt.mean(axis=0, keepdims=True)
    mu_Yt = Yt.mean(axis=0, keepdims=True)
    Xt_c, Yt_c = Xt - mu_Xt, Yt - mu_Yt

    _, _, Vxt_c = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt_c = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_c = Vxt_c.T.astype(np.float32)
    Vy_c = Vyt_c.T.astype(np.float32)

    _, _, Vxt_u = np.linalg.svd(Xt.astype(np.float64), full_matrices=False)
    _, _, Vyt_u = np.linalg.svd(Yt.astype(np.float64), full_matrices=False)
    Vx_u = Vxt_u.T.astype(np.float32)
    Vy_u = Vyt_u.T.astype(np.float32)

    W_unc_512 = fit_orthogonal_procrustes(Xt, Yt)
    W_cen_512 = fit_orthogonal_procrustes(Xt_c, Yt_c)

    vx192, vy192 = Vx_c[:, :192], Vy_c[:, :192]
    w192 = fit_orthogonal_procrustes(Xt_c @ vx192, Yt_c @ vy192)
    vx192_u, vy192_u = Vx_u[:, :192], Vy_u[:, :192]
    w192_u = fit_orthogonal_procrustes(Xt @ vx192_u, Yt @ vy192_u)

    # =========================================================================
    # 1. Cross-Domain Calibration Experiment (H1)
    # =========================================================================
    def eval_calibrated(
        Xa_test: np.ndarray,
        Yi_test: np.ndarray,
        Xa_cal: np.ndarray | None,
        Yi_cal: np.ndarray | None,
        use_cal_for_csls: bool,
    ) -> dict[str, Any]:
        if Xa_cal is None or Yi_cal is None:
            # Uncentered
            r_a2i = compute_ranks_and_ap(Xa_test @ vx192_u @ w192_u, Yi_test @ vy192_u, use_csls=True, k_csls=10)
            r_i2a = compute_ranks_and_ap(Xa_test @ W_unc_512, Yi_test, use_csls=True, k_csls=10)
            g512 = gap_l2(Xa_test @ W_unc_512, Yi_test)
        else:
            mu_xa = Xa_cal.mean(axis=0, keepdims=True)
            mu_yi = Yi_cal.mean(axis=0, keepdims=True)
            am_a2i = (Xa_test - mu_xa) @ vx192 @ w192
            it_a2i = (Yi_test - mu_yi) @ vy192
            am_i2a = (Xa_test - mu_xa) @ W_cen_512
            it_i2a = Yi_test - mu_yi
            g512 = gap_l2(am_i2a, it_i2a)
            if use_cal_for_csls:
                r_a2i = compute_ranks_and_ap(
                    am_a2i, it_a2i, use_csls=True, k_csls=10,
                    audio_cal_mapped=(Xa_cal - mu_xa) @ vx192 @ w192,
                )
                r_i2a = compute_ranks_and_ap(
                    am_i2a, it_i2a, use_csls=True, k_csls=10,
                    image_cal_target=Yi_cal - mu_yi,
                )
            else:
                r_a2i = compute_ranks_and_ap(am_a2i, it_a2i, use_csls=True, k_csls=10)
                r_i2a = compute_ranks_and_ap(am_i2a, it_i2a, use_csls=True, k_csls=10)
        return {
            "a2i_r1": round(r_a2i["a2i_r1"], 2),
            "a2i_r5": round(r_a2i["a2i_r5"], 2),
            "a2i_map": round(r_a2i["a2i_map"], 2),
            "i2a_r1": round(r_i2a["i2a_r1"], 2),
            "i2a_r5": round(r_i2a["i2a_r5"], 2),
            "i2a_map": round(r_i2a["i2a_map"], 2),
            "gap_l2_512": round(g512, 4),
            "ap_a2i": r_a2i["ap_a2i"],
            "ap_i2a": r_i2a["ap_i2a"],
        }

    cross_rows: list[dict[str, Any]] = []
    test_configs = [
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

    for test_name, Xa_te, Yi_te, regimes in test_configs:
        results_by_name = {}
        for reg_name, Xa_c, Yi_c, use_cal_csls in regimes:
            res = eval_calibrated(Xa_te, Yi_te, Xa_c, Yi_c, use_cal_csls)
            results_by_name[reg_name] = res
        uncent = results_by_name["Uncentered (CSLS)"]
        oracle_key = [k for k in results_by_name if "Oracle" in k][0]
        oracle = results_by_name[oracle_key]
        for reg_name, res in results_by_name.items():
            cross_rows.append({
                "test_dataset": test_name,
                "regime": reg_name,
                "a2i_r1": res["a2i_r1"],
                "a2i_r5": res["a2i_r5"],
                "a2i_map": res["a2i_map"],
                "i2a_r1": res["i2a_r1"],
                "i2a_r5": res["i2a_r5"],
                "i2a_map": res["i2a_map"],
                "gap_l2_512": res["gap_l2_512"],
                "p_vs_uncent_a2i": round(paired_signflip_pvalue(res["ap_a2i"], uncent["ap_a2i"]), 4),
                "p_vs_uncent_i2a": round(paired_signflip_pvalue(res["ap_i2a"], uncent["ap_i2a"]), 4),
                "p_vs_oracle_a2i": round(paired_signflip_pvalue(res["ap_a2i"], oracle["ap_a2i"]), 4),
                "p_vs_oracle_i2a": round(paired_signflip_pvalue(res["ap_i2a"], oracle["ap_i2a"]), 4),
            })

    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(OUT_DIR / "h1_cross_domain_calibration.csv", index=False)

    # Disjoint in-domain gap on 5-seed Flickr-4k
    seeds = [42, 123, 2026, 7, 99]
    disjoint_gaps: dict[str, list[float]] = {"100": [], "250": [], "1000": []}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(Xa_flk))
        cal_pool, test_idx = perm[:1000], perm[1000:]
        Xa_te, Yi_te = Xa_flk[test_idx], Yi_flk[test_idx]
        for n_cal in [100, 250, 1000]:
            sub = cal_pool[:n_cal]
            mu_xa = Xa_flk[sub].mean(axis=0, keepdims=True)
            mu_yi = Yi_flk[sub].mean(axis=0, keepdims=True)
            disjoint_gaps[str(n_cal)].append(gap_l2((Xa_te - mu_xa) @ W_cen_512, Yi_te - mu_yi))
    gap_summary = {
        k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4)}
        for k, v in disjoint_gaps.items()
    }
    (OUT_DIR / "h1_disjoint_gap_stats.json").write_text(json.dumps(gap_summary, indent=2), encoding="utf-8")

    # =========================================================================
    # 2. H3 PCA Sweep with 1,000-Resample Query Bootstrap Std Bands
    # =========================================================================
    ks_all = [16, 32, 64, 96, 128, 192, 256, 384, 512]
    boot_rows: list[dict[str, Any]] = []
    for ds_name, Xa, Yi in [("Flickr-5000", Xa_flk, Yi_flk), ("AVE-4097", Xa_ave, Yi_ave)]:
        mu_xa = Xa.mean(axis=0, keepdims=True)
        mu_yi = Yi.mean(axis=0, keepdims=True)
        Xa_c, Yi_c = Xa - mu_xa, Yi - mu_yi
        for k in ks_all:
            if k == 512:
                am, it = Xa_c @ W_cen_512, Yi_c
            else:
                vx, vy = Vx_c[:, :k], Vy_c[:, :k]
                wk = fit_orthogonal_procrustes(Xt_c @ vx, Yt_c @ vy)
                am, it = Xa_c @ vx @ wk, Yi_c @ vy
            res = compute_ranks_and_ap(am, it, use_csls=True, k_csls=10)
            boot_rows.append({
                "dataset": ds_name,
                "k": k,
                "csls_a2i_map": round(res["a2i_map"], 2),
                "csls_a2i_map_boot_std": round(bootstrap_std(res["ap_a2i"]), 3),
                "csls_i2a_map": round(res["i2a_map"], 2),
                "csls_i2a_map_boot_std": round(bootstrap_std(res["ap_i2a"]), 3),
            })
    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(OUT_DIR / "h3_pca_sweep_bootstrap.csv", index=False)

    print("=== 1. CROSS-DOMAIN CALIBRATION ===")
    print(df_cross.to_string(index=False))
    print("\n=== 2. DISJOINT IN-DOMAIN CENTROID L2 GAP (Flickr-4k, 5 seeds) ===")
    print(json.dumps(gap_summary, indent=2))
    print("\n=== 3. PCA SWEEP BOOTSTRAP STD (1,000 resamples) ===")
    print(df_boot.to_string(index=False))


if __name__ == "__main__":
    main()
