from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.compute_icisn_metrics import (
    compute_ranks_and_ap,
    get_cpu_info,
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


def spectral_stats(X_centered: np.ndarray) -> dict[str, Any]:
    _, s, Vt = np.linalg.svd(X_centered.astype(np.float64), full_matrices=False)
    lam = s ** 2
    total = float(lam.sum())
    pr_eff_rank = float((total ** 2) / np.sum(lam ** 2))
    p = lam / total
    shannon_eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-15))))
    cumvar = np.cumsum(lam) / total
    thresholds = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
    k_at_var = {f"{int(t * 100)}%": int(np.searchsorted(cumvar, t) + 1) for t in thresholds}
    return {
        "pr_eff_rank": round(pr_eff_rank, 2),
        "shannon_eff_rank": round(shannon_eff_rank, 2),
        "k_at_cumvar": k_at_var,
        "cumvar": cumvar,
        "singular_values": s,
        "V": Vt.T.astype(np.float32),
    }


def per_pc_alignment(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise Pearson r and cosine similarity between U and V (N x D)."""
    U64 = U.astype(np.float64)
    V64 = V.astype(np.float64)
    dot = np.sum(U64 * V64, axis=0)
    norm_u = np.linalg.norm(U64, axis=0) + 1e-12
    norm_v = np.linalg.norm(V64, axis=0) + 1e-12
    cos_j = dot / (norm_u * norm_v)

    Uc = U64 - U64.mean(axis=0, keepdims=True)
    Vc = V64 - V64.mean(axis=0, keepdims=True)
    dot_c = np.sum(Uc * Vc, axis=0)
    r_j = dot_c / ((np.linalg.norm(Uc, axis=0) + 1e-12) * (np.linalg.norm(Vc, axis=0) + 1e-12))
    return r_j, cos_j


def rolling_mean(arr: np.ndarray, window: int = 16) -> np.ndarray:
    s = pd.Series(arr)
    return s.rolling(window=window, min_periods=1, center=True).mean().to_numpy()


def first_drop_below(arr: np.ndarray, thresh: float) -> int:
    idx = np.where(arr < thresh)[0]
    return int(idx[0]) if len(idx) > 0 else int(len(arr))


def run_part1_anchor_spectral(
    Xt: np.ndarray,
    Yt: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray]:
    print("[v3] Part 1: Anchor-only spectral analysis & per-PC alignment quality...")
    mu_Xt, mu_Yt = Xt.mean(0, keepdims=True), Yt.mean(0, keepdims=True)
    Xt_c, Yt_c = Xt - mu_Xt, Yt - mu_Yt

    spec_x = spectral_stats(Xt_c)
    spec_y = spectral_stats(Yt_c)
    Vx_full, Vy_full = spec_x["V"], spec_y["V"]
    W_full = fit_orthogonal_procrustes(Xt_c, Yt_c)

    # Full-anchor per-PC correlation (in-sample reference)
    full_a2i_r, full_a2i_cos = per_pc_alignment((Xt_c @ W_full) @ Vy_full, Yt_c @ Vy_full)
    full_i2a_r, full_i2a_cos = per_pc_alignment((Yt_c @ W_full.T) @ Vx_full, Xt_c @ Vx_full)

    # 80/20 held-out split (seed=42)
    n = len(Xt)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_tr = int(0.8 * n)
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    Xt_tr, Yt_tr = Xt[tr_idx], Yt[tr_idx]
    Xt_va, Yt_va = Xt[va_idx], Yt[va_idx]
    mu_xtr, mu_ytr = Xt_tr.mean(0, keepdims=True), Yt_tr.mean(0, keepdims=True)
    Xt_tr_c, Yt_tr_c = Xt_tr - mu_xtr, Yt_tr - mu_ytr
    Xt_va_c, Yt_va_c = Xt_va - mu_xtr, Yt_va - mu_ytr

    _, _, Vxt_tr = np.linalg.svd(Xt_tr_c.astype(np.float64), full_matrices=False)
    _, _, Vyt_tr = np.linalg.svd(Yt_tr_c.astype(np.float64), full_matrices=False)
    Vx_tr, Vy_tr = Vxt_tr.T.astype(np.float32), Vyt_tr.T.astype(np.float32)
    W_tr = fit_orthogonal_procrustes(Xt_tr_c, Yt_tr_c)

    # Held-out per-PC alignment onto target and source PCs
    # A2I target = CLIP PCs (Vy_tr); A2I source = CLAP PCs (Vx_tr) == I2A target!
    ho_a2i_tgt_r, ho_a2i_tgt_cos = per_pc_alignment((Xt_va_c @ W_tr) @ Vy_tr, Yt_va_c @ Vy_tr)
    ho_i2a_tgt_r, ho_i2a_tgt_cos = per_pc_alignment((Yt_va_c @ W_tr.T) @ Vx_tr, Xt_va_c @ Vx_tr)
    # Explicitly check source PCs for A2I (CLAP PCs) and I2A (CLIP PCs)
    ho_a2i_src_r, ho_a2i_src_cos = per_pc_alignment(Xt_va_c @ Vx_tr, (Yt_va_c @ W_tr.T) @ Vx_tr)
    ho_i2a_src_r, ho_i2a_src_cos = per_pc_alignment(Yt_va_c @ Vy_tr, (Xt_va_c @ W_tr) @ Vy_tr)

    # Held-out 80/20 anchor retrieval sweep over k
    ks_cv = [16, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512]
    ho80_sweep: list[dict[str, Any]] = []
    for k in ks_cv:
        if k == 512:
            am_va, it_va = Xt_va_c @ W_tr, Yt_va_c
        else:
            vx_k, vy_k = Vx_tr[:, :k], Vy_tr[:, :k]
            wk = fit_orthogonal_procrustes(Xt_tr_c @ vx_k, Yt_tr_c @ vy_k)
            am_va, it_va = (Xt_va_c @ vx_k) @ wk, Yt_va_c @ vy_k
        rc = compute_ranks_and_ap(am_va, it_va, use_csls=False)
        A_n = l2_normalize_rows(am_va)
        I_n = l2_normalize_rows(it_va)
        mean_cos = float(np.mean(np.sum(A_n * I_n, axis=1)))
        ho80_sweep.append({
            "k": k,
            "a2i_map": round(rc["a2i_map"], 3),
            "i2a_map": round(rc["i2a_map"], 3),
            "a2i_r1": round(rc["a2i_r1"], 3),
            "i2a_r1": round(rc["i2a_r1"], 3),
            "mean_pair_cos": round(mean_cos, 4),
            "a2i_skew": round(rc["hub_skew_a2i"], 3),
            "i2a_skew": round(rc["hub_skew_i2a"], 3),
        })

    # 5-fold CV on the 10,192 anchors (seed=42)
    folds = np.array_split(perm, 5)
    cv_a2i_tgt_r = np.zeros((5, 512), dtype=np.float64)
    cv_i2a_tgt_r = np.zeros((5, 512), dtype=np.float64)
    cv_a2i_tgt_cos = np.zeros((5, 512), dtype=np.float64)
    cv_i2a_tgt_cos = np.zeros((5, 512), dtype=np.float64)
    cv_k_scores: dict[int, dict[str, list[float]]] = {
        k: {"a2i_map": [], "i2a_map": [], "mean_pair_cos": [], "a2i_skew": [], "i2a_skew": []} for k in ks_cv
    }
    for f_idx in range(5):
        f_va = folds[f_idx]
        f_tr = np.concatenate([folds[j] for j in range(5) if j != f_idx])
        Xtr, Ytr = Xt[f_tr], Yt[f_tr]
        Xva, Yva = Xt[f_va], Yt[f_va]
        mx, my = Xtr.mean(0, keepdims=True), Ytr.mean(0, keepdims=True)
        Xtr_c, Ytr_c = Xtr - mx, Ytr - my
        Xva_c, Yva_c = Xva - mx, Yva - my
        _, _, Vxt_f = np.linalg.svd(Xtr_c.astype(np.float64), full_matrices=False)
        _, _, Vyt_f = np.linalg.svd(Ytr_c.astype(np.float64), full_matrices=False)
        Vx_f, Vy_f = Vxt_f.T.astype(np.float32), Vyt_f.T.astype(np.float32)
        W_f = fit_orthogonal_procrustes(Xtr_c, Ytr_c)

        r_a, c_a = per_pc_alignment((Xva_c @ W_f) @ Vy_f, Yva_c @ Vy_f)
        r_i, c_i = per_pc_alignment((Yva_c @ W_f.T) @ Vx_f, Xva_c @ Vx_f)
        cv_a2i_tgt_r[f_idx], cv_a2i_tgt_cos[f_idx] = r_a, c_a
        cv_i2a_tgt_r[f_idx], cv_i2a_tgt_cos[f_idx] = r_i, c_i

        for k in ks_cv:
            if k == 512:
                am_f, it_f = Xva_c @ W_f, Yva_c
            else:
                vx_k, vy_k = Vx_f[:, :k], Vy_f[:, :k]
                wk = fit_orthogonal_procrustes(Xtr_c @ vx_k, Ytr_c @ vy_k)
                am_f, it_f = (Xva_c @ vx_k) @ wk, Yva_c @ vy_k
            rc = compute_ranks_and_ap(am_f, it_f, use_csls=False)
            An, In = l2_normalize_rows(am_f), l2_normalize_rows(it_f)
            cv_k_scores[k]["a2i_map"].append(rc["a2i_map"])
            cv_k_scores[k]["i2a_map"].append(rc["i2a_map"])
            cv_k_scores[k]["mean_pair_cos"].append(float(np.mean(np.sum(An * In, axis=1))))
            cv_k_scores[k]["a2i_skew"].append(rc["hub_skew_a2i"])
            cv_k_scores[k]["i2a_skew"].append(rc["hub_skew_i2a"])

    cv5_sweep = []
    for k in ks_cv:
        d = cv_k_scores[k]
        cv5_sweep.append({
            "k": k,
            "a2i_map_mean": round(float(np.mean(d["a2i_map"])), 3),
            "a2i_map_std": round(float(np.std(d["a2i_map"], ddof=1)), 3),
            "i2a_map_mean": round(float(np.mean(d["i2a_map"])), 3),
            "i2a_map_std": round(float(np.std(d["i2a_map"], ddof=1)), 3),
            "mean_pair_cos": round(float(np.mean(d["mean_pair_cos"])), 4),
            "a2i_skew_mean": round(float(np.mean(d["a2i_skew"])), 3),
            "i2a_skew_mean": round(float(np.mean(d["i2a_skew"])), 3),
        })

    # Rolling means for per-PC correlation rule (window=16)
    cv_a2i_r_mean = cv_a2i_tgt_r.mean(axis=0)
    cv_i2a_r_mean = cv_i2a_tgt_r.mean(axis=0)
    roll16_ho_a2i = rolling_mean(ho_a2i_tgt_r, 16)
    roll16_ho_i2a = rolling_mean(ho_i2a_tgt_r, 16)
    roll16_cv_a2i = rolling_mean(cv_a2i_r_mean, 16)
    roll16_cv_i2a = rolling_mean(cv_i2a_r_mean, 16)

    # Save v3_per_pc_corr.csv
    per_pc_df = pd.DataFrame({
        "pc_index": np.arange(1, 513),
        "clap_cumvar": np.round(spec_x["cumvar"], 6),
        "clip_cumvar": np.round(spec_y["cumvar"], 6),
        "clap_sv": np.round(spec_x["singular_values"], 6),
        "clip_sv": np.round(spec_y["singular_values"], 6),
        "ho80_a2i_tgt_clip_r": np.round(ho_a2i_tgt_r, 5),
        "ho80_a2i_tgt_clip_cos": np.round(ho_a2i_tgt_cos, 5),
        "ho80_i2a_tgt_clap_r": np.round(ho_i2a_tgt_r, 5),
        "ho80_i2a_tgt_clap_cos": np.round(ho_i2a_tgt_cos, 5),
        "ho80_a2i_src_clap_r": np.round(ho_a2i_src_r, 5),
        "ho80_i2a_src_clip_r": np.round(ho_i2a_src_r, 5),
        "cv5_a2i_tgt_clip_r_mean": np.round(cv_a2i_r_mean, 5),
        "cv5_a2i_tgt_clip_r_std": np.round(cv_a2i_tgt_r.std(axis=0, ddof=1), 5),
        "cv5_i2a_tgt_clap_r_mean": np.round(cv_i2a_r_mean, 5),
        "cv5_i2a_tgt_clap_r_std": np.round(cv_i2a_tgt_r.std(axis=0, ddof=1), 5),
        "roll16_cv5_a2i_r": np.round(roll16_cv_a2i, 5),
        "roll16_cv5_i2a_r": np.round(roll16_cv_i2a, 5),
        "full_a2i_tgt_clip_r": np.round(full_a2i_r, 5),
        "full_i2a_tgt_clap_r": np.round(full_i2a_r, 5),
    })
    per_pc_df.to_csv(OUT_DIR / "v3_per_pc_corr.csv", index=False)

    # Band summary of per-PC correlation (PCs 1-64, 65-128, 129-192, 193-256, 257-384, 385-512)
    bands = [(1, 64), (65, 128), (129, 192), (193, 256), (257, 384), (385, 512)]
    band_summary = []
    for lo, hi in bands:
        sl = slice(lo - 1, hi)
        band_summary.append({
            "pc_band": f"{lo}-{hi}",
            "ho80_a2i_tgt_clip_r_mean": round(float(ho_a2i_tgt_r[sl].mean()), 4),
            "ho80_i2a_tgt_clap_r_mean": round(float(ho_i2a_tgt_r[sl].mean()), 4),
            "cv5_a2i_tgt_clip_r_mean": round(float(cv_a2i_r_mean[sl].mean()), 4),
            "cv5_i2a_tgt_clap_r_mean": round(float(cv_i2a_r_mean[sl].mean()), 4),
            "clip_var_in_band_pct": round(float((spec_y["cumvar"][hi - 1] - (spec_y["cumvar"][lo - 2] if lo > 1 else 0.0)) * 100), 2),
            "clap_var_in_band_pct": round(float((spec_x["cumvar"][hi - 1] - (spec_x["cumvar"][lo - 2] if lo > 1 else 0.0)) * 100), 2),
        })

    # Anchor-only selection rules
    best_ho80_a2i = max(ho80_sweep, key=lambda r: r["a2i_map"])["k"]
    best_ho80_i2a = max(ho80_sweep, key=lambda r: r["i2a_map"])["k"]
    best_ho80_cos = max(ho80_sweep, key=lambda r: r["mean_pair_cos"])["k"]
    best_cv5_a2i = max(cv5_sweep, key=lambda r: r["a2i_map_mean"])["k"]
    best_cv5_i2a = max(cv5_sweep, key=lambda r: r["i2a_map_mean"])["k"]
    best_cv5_cos = max(cv5_sweep, key=lambda r: r["mean_pair_cos"])["k"]

    rules = {
        "rule_a_target_cumvar_90pct": {
            "description": "Smallest k reaching 90% cumulative explained variance in target anchor space (CLIP for A2I, CLAP for I2A)",
            "k_A2I": spec_y["k_at_cumvar"]["90%"],
            "k_I2A": spec_x["k_at_cumvar"]["90%"],
        },
        "rule_a_target_cumvar_95pct": {
            "description": "Smallest k reaching 95% cumulative explained variance in target anchor space (CLIP for A2I, CLAP for I2A)",
            "k_A2I": spec_y["k_at_cumvar"]["95%"],
            "k_I2A": spec_x["k_at_cumvar"]["95%"],
        },
        "rule_a_target_cumvar_98pct": {
            "description": "Smallest k reaching 98% cumulative explained variance in target anchor space (CLIP for A2I, CLAP for I2A)",
            "k_A2I": spec_y["k_at_cumvar"]["98%"],
            "k_I2A": spec_x["k_at_cumvar"]["98%"],
        },
        "rule_b_heldout80_20_anchor_map": {
            "description": "Maximizes held-out (20%) text-anchor Cosine mAP on each direction separately",
            "k_A2I": best_ho80_a2i,
            "k_I2A": best_ho80_i2a,
            "k_max_mean_pair_cos": best_ho80_cos,
        },
        "rule_b_cv5_anchor_map": {
            "description": "Maximizes 5-fold CV text-anchor Cosine mAP on each direction separately",
            "k_A2I": best_cv5_a2i,
            "k_I2A": best_cv5_i2a,
            "k_max_mean_pair_cos": best_cv5_cos,
        },
        "rule_c_per_pc_roll16_r_gt_0p20_ho80": {
            "description": "First PC where 16-PC rolling mean of held-out target-space Pearson r drops below 0.20",
            "k_A2I": first_drop_below(roll16_ho_a2i, 0.20),
            "k_I2A": first_drop_below(roll16_ho_i2a, 0.20),
        },
        "rule_c_per_pc_roll16_r_gt_0p10_ho80": {
            "description": "First PC where 16-PC rolling mean of held-out target-space Pearson r drops below 0.10",
            "k_A2I": first_drop_below(roll16_ho_a2i, 0.10),
            "k_I2A": first_drop_below(roll16_ho_i2a, 0.10),
        },
        "rule_c_per_pc_roll16_r_gt_0p20_cv5": {
            "description": "First PC where 16-PC rolling mean of 5-fold CV target-space Pearson r drops below 0.20",
            "k_A2I": first_drop_below(roll16_cv_a2i, 0.20),
            "k_I2A": first_drop_below(roll16_cv_i2a, 0.20),
        },
        "rule_c_per_pc_roll16_r_gt_0p10_cv5": {
            "description": "First PC where 16-PC rolling mean of 5-fold CV target-space Pearson r drops below 0.10",
            "k_A2I": first_drop_below(roll16_cv_a2i, 0.10),
            "k_I2A": first_drop_below(roll16_cv_i2a, 0.10),
        },
    }

    spectral_out = {
        "n_anchors": int(n),
        "clap_text_anchors": {
            "pr_eff_rank": spec_x["pr_eff_rank"],
            "shannon_eff_rank": spec_x["shannon_eff_rank"],
            "k_at_cumvar": spec_x["k_at_cumvar"],
        },
        "clip_text_anchors": {
            "pr_eff_rank": spec_y["pr_eff_rank"],
            "shannon_eff_rank": spec_y["shannon_eff_rank"],
            "k_at_cumvar": spec_y["k_at_cumvar"],
        },
        "per_pc_band_summary": band_summary,
        "anchor_only_rules": rules,
        "heldout_80_20_anchor_sweep": ho80_sweep,
        "cv5_anchor_sweep": cv5_sweep,
    }
    (OUT_DIR / "v3_anchor_spectral.json").write_text(json.dumps(spectral_out, indent=2), encoding="utf-8")
    return spectral_out, per_pc_df, Vx_full, Vy_full


def fit_pca_op_map(
    Xt_c: np.ndarray, Yt_c: np.ndarray, Vx: np.ndarray, Vy: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if k >= 512:
        return np.eye(512, dtype=np.float32), np.eye(512, dtype=np.float32), fit_orthogonal_procrustes(Xt_c, Yt_c)
    vx, vy = Vx[:, :k], Vy[:, :k]
    return vx, vy, fit_orthogonal_procrustes(Xt_c @ vx, Yt_c @ vy)


def apply_map(Xa_c: np.ndarray, Yi_c: np.ndarray, op_tuple: tuple[np.ndarray, np.ndarray, np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray]:
    vx, vy, w = op_tuple
    if k >= 512:
        return Xa_c @ w, Yi_c
    return (Xa_c @ vx) @ w, Yi_c @ vy


def run_part2_pca_cosine_sweep(
    datasets: list[tuple[str, np.ndarray, np.ndarray]],
    op_maps_c: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ks_sweep: list[int],
) -> tuple[pd.DataFrame, dict[str, dict[int, dict[str, Any]]]]:
    print("[v3] Part 2: PCA sweep under plain Cosine similarity...")
    rows: list[dict[str, Any]] = []
    all_res: dict[str, dict[int, dict[str, Any]]] = {}

    for ds_name, Xa, Yi in datasets:
        Xa_c = Xa - Xa.mean(0, keepdims=True)
        Yi_c = Yi - Yi.mean(0, keepdims=True)
        ds_res: dict[int, dict[str, Any]] = {}
        for k in ks_sweep:
            am, it = apply_map(Xa_c, Yi_c, op_maps_c[k], k)
            ds_res[k] = compute_ranks_and_ap(am, it, use_csls=False)
        all_res[ds_name] = ds_res
        ref512 = ds_res[512]

        for k in ks_sweep:
            rc = ds_res[k]
            for d in ("a2i", "i2a"):
                ap_k = rc[f"ap_{d}"]
                ap_512 = ref512[f"ap_{d}"]
                p_perm = 1.0 if k == 512 else paired_signflip_pvalue(ap_k, ap_512, n_perm=10000, seed=42)
                rows.append({
                    "dataset": ds_name,
                    "direction": d.upper(),
                    "k": k,
                    "r1": round(rc[f"{d}_r1"], 2),
                    "r5": round(rc[f"{d}_r5"], 2),
                    "map": round(rc[f"{d}_map"], 2),
                    "map_std": round(bootstrap_std(ap_k, n_boot=1000, seed=42), 3),
                    "diff_vs_512_pp": round(rc[f"{d}_map"] - ref512[f"{d}_map"], 2),
                    "p_perm_vs_512": p_perm,
                    "skew": round(rc[f"hub_skew_{d}"], 2),
                    "max_hub": rc[f"max_hub_{d}"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v3_pca_cosine_sweep.csv", index=False)
    return df, all_res


def benchmark_cpu_fit_time(Xt: np.ndarray, Yt: np.ndarray, k_a2i: int, k_i2a: int, n_runs: int = 10, uncentered: bool = False) -> dict[str, float]:
    times: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        if uncentered:
            _ = fit_orthogonal_procrustes(Xt, Yt)
        else:
            Xt_c = Xt - Xt.mean(0, keepdims=True)
            Yt_c = Yt - Yt.mean(0, keepdims=True)
            ks_needed = sorted(set([k_a2i, k_i2a]))
            need_pca = any(k < 512 for k in ks_needed)
            if need_pca:
                _, _, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
                _, _, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
                Vx, Vy = Vxt.T.astype(np.float32), Vyt.T.astype(np.float32)
            for k in ks_needed:
                if k >= 512:
                    _ = fit_orthogonal_procrustes(Xt_c, Yt_c)
                else:
                    vx, vy = Vx[:, :k], Vy[:, :k]
                    _ = fit_orthogonal_procrustes(Xt_c @ vx, Yt_c @ vy)
        times.append(time.perf_counter() - t0)
    return {
        "mean_sec": round(float(np.mean(times)), 4),
        "std_sec": round(float(np.std(times, ddof=1)), 4),
        "n_runs": n_runs,
    }


def run_part3_main_results(
    Xt: np.ndarray, Yt: np.ndarray,
    Xt_c: np.ndarray, Yt_c: np.ndarray,
    Vx_c: np.ndarray, Vy_c: np.ndarray,
    W_unc_512: np.ndarray,
    datasets: list[tuple[str, np.ndarray, np.ndarray]],
    op_maps_c: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    spectral_out: dict[str, Any],
) -> dict[str, Any]:
    print("[v3] Part 3: Main Results Table 1 under plain Cosine + CPU timing...")
    rules = spectral_out["anchor_only_rules"]

    # Collect candidate directional (k_A2I, k_I2A) pairs
    candidate_pairs: list[tuple[str, int, int]] = [
        ("PCA-(128, 512) + Cosine", 128, 512),
        ("PCA-(192, 512) + Cosine", 192, 512),
        ("PCA-(256, 512) + Cosine", 256, 512),
    ]
    rule_pairs = [
        ("Rule-A-90pct-TargetVar", rules["rule_a_target_cumvar_90pct"]["k_A2I"], rules["rule_a_target_cumvar_90pct"]["k_I2A"]),
        ("Rule-A-95pct-TargetVar", rules["rule_a_target_cumvar_95pct"]["k_A2I"], rules["rule_a_target_cumvar_95pct"]["k_I2A"]),
        ("Rule-B-CV5-AnchorMap", rules["rule_b_cv5_anchor_map"]["k_A2I"], rules["rule_b_cv5_anchor_map"]["k_I2A"]),
        ("Rule-C-Roll16-r0.20-CV5", rules["rule_c_per_pc_roll16_r_gt_0p20_cv5"]["k_A2I"], rules["rule_c_per_pc_roll16_r_gt_0p20_cv5"]["k_I2A"]),
        ("Rule-C-Roll16-r0.10-CV5", rules["rule_c_per_pc_roll16_r_gt_0p10_cv5"]["k_A2I"], rules["rule_c_per_pc_roll16_r_gt_0p10_cv5"]["k_I2A"]),
    ]
    seen_pairs = {(128, 512), (192, 512), (256, 512), (512, 512)}
    for label, ka, ki in rule_pairs:
        if (ka, ki) not in seen_pairs:
            candidate_pairs.append((f"PCA-({ka}, {ki}) [{label}] + Cosine", ka, ki))
            seen_pairs.add((ka, ki))

    # Ensure op_maps_c has all needed k values
    for _, ka, ki in candidate_pairs:
        for k in (ka, ki):
            if k not in op_maps_c:
                op_maps_c[k] = fit_pca_op_map(Xt_c, Yt_c, Vx_c, Vy_c, k)

    # Precompute timings
    timings: dict[str, dict[str, float]] = {
        "Naive OP (Uncentered + 512-d OP + Cosine)": benchmark_cpu_fit_time(Xt, Yt, 512, 512, n_runs=10, uncentered=True),
        "Centered + 512-d OP + Cosine": benchmark_cpu_fit_time(Xt, Yt, 512, 512, n_runs=10, uncentered=False),
    }
    for name, ka, ki in candidate_pairs:
        timings[name] = benchmark_cpu_fit_time(Xt, Yt, ka, ki, n_runs=10, uncentered=False)

    results_by_ds: dict[str, list[dict[str, Any]]] = {}
    for ds_name, Xa, Yi in datasets:
        Xa_c, Yi_c = Xa - Xa.mean(0, keepdims=True), Yi - Yi.mean(0, keepdims=True)
        r_naive = compute_ranks_and_ap(Xa @ W_unc_512, Yi, use_csls=False)
        am_512, it_512 = apply_map(Xa_c, Yi_c, op_maps_c[512], 512)
        r_512 = compute_ranks_and_ap(am_512, it_512, use_csls=False)

        def pack(variant: str, ka: int, ki: int, ra: dict[str, Any], ri: dict[str, Any]) -> dict[str, Any]:
            return {
                "variant": variant,
                "k_a2i": ka,
                "k_i2a": ki,
                "a2i_r1": round(ra["a2i_r1"], 2),
                "a2i_r5": round(ra["a2i_r5"], 2),
                "a2i_map": round(ra["a2i_map"], 2),
                "a2i_map_std": round(bootstrap_std(ra["ap_a2i"], 1000, 42), 3),
                "a2i_skew": round(ra["hub_skew_a2i"], 2),
                "a2i_max_hub": ra["max_hub_a2i"],
                "p_perm_a2i_vs_c512": paired_signflip_pvalue(ra["ap_a2i"], r_512["ap_a2i"], 10000, 42),
                "i2a_r1": round(ri["i2a_r1"], 2),
                "i2a_r5": round(ri["i2a_r5"], 2),
                "i2a_map": round(ri["i2a_map"], 2),
                "i2a_map_std": round(bootstrap_std(ri["ap_i2a"], 1000, 42), 3),
                "i2a_skew": round(ri["hub_skew_i2a"], 2),
                "i2a_max_hub": ri["max_hub_i2a"],
                "p_perm_i2a_vs_c512": paired_signflip_pvalue(ri["ap_i2a"], r_512["ap_i2a"], 10000, 42),
                "cpu_fit_time_sec": timings[variant],
            }

        ds_rows = [
            pack("Naive OP (Uncentered + 512-d OP + Cosine)", 512, 512, r_naive, r_naive),
            pack("Centered + 512-d OP + Cosine", 512, 512, r_512, r_512),
        ]
        for name, ka, ki in candidate_pairs:
            am_a, it_a = apply_map(Xa_c, Yi_c, op_maps_c[ka], ka)
            am_i, it_i = apply_map(Xa_c, Yi_c, op_maps_c[ki], ki)
            ra = compute_ranks_and_ap(am_a, it_a, use_csls=False)
            ri = ra if ka == ki else compute_ranks_and_ap(am_i, it_i, use_csls=False)
            ds_rows.append(pack(name, ka, ki, ra, ri))
        results_by_ds[ds_name] = ds_rows

    out = {
        "cpu_info": get_cpu_info(),
        "rule_selected_pairs": {label: {"k_a2i": ka, "k_i2a": ki} for label, ka, ki in rule_pairs},
        "results": results_by_ds,
    }
    (OUT_DIR / "v3_main_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_part4_calibration_and_cross_domain(
    Xa_flk: np.ndarray, Yi_flk: np.ndarray,
    Xa_ave: np.ndarray, Yi_ave: np.ndarray, ave_meta: pd.DataFrame,
    op_maps_c: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    W_unc_512: np.ndarray,
    directional_configs: list[tuple[str, int, int]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[v3] Part 4: Inductive calibration & cross-domain under plain Cosine...")
    seeds = [42, 123, 2026, 7, 99]
    cal_sizes = [25, 50, 100, 250, 500, 1000]
    raw_rows: list[dict[str, Any]] = []

    def eval_pair(
        Xa_te: np.ndarray, Yi_te: np.ndarray,
        mx: np.ndarray | None, my: np.ndarray | None,
        ka: int, ki: int,
    ) -> dict[str, Any]:
        if mx is None or my is None:
            am_a, it_a = Xa_te @ W_unc_512, Yi_te
            am_i, it_i = am_a, it_a
        else:
            Xa_c, Yi_c = Xa_te - mx, Yi_te - my
            am_a, it_a = apply_map(Xa_c, Yi_c, op_maps_c[ka], ka)
            am_i, it_i = (am_a, it_a) if ka == ki else apply_map(Xa_c, Yi_c, op_maps_c[ki], ki)
        ra = compute_ranks_and_ap(am_a, it_a, use_csls=False)
        ri = ra if (ka == ki or mx is None) else compute_ranks_and_ap(am_i, it_i, use_csls=False)
        return {
            "a2i_r1": ra["a2i_r1"], "a2i_r5": ra["a2i_r5"], "a2i_map": ra["a2i_map"],
            "a2i_skew": ra["hub_skew_a2i"], "a2i_gap_l2": gap_l2(am_a, it_a),
            "i2a_r1": ri["i2a_r1"], "i2a_r5": ri["i2a_r5"], "i2a_map": ri["i2a_map"],
            "i2a_skew": ri["hub_skew_i2a"], "i2a_gap_l2": gap_l2(am_i, it_i),
            "ap_a2i": ra["ap_a2i"], "ap_i2a": ri["ap_i2a"],
        }

    # Flickr-4k (5 seeds)
    for cfg_name, ka, ki in directional_configs:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(Xa_flk))
            cal_pool, test_idx = perm[:1000], perm[1000:]
            Xa_te, Yi_te = Xa_flk[test_idx], Yi_flk[test_idx]
            mu_xa_or, mu_yi_or = Xa_te.mean(0, keepdims=True), Yi_te.mean(0, keepdims=True)

            for regime, n_cal, mx, my in [
                ("Uncentered_Cosine", 0, None, None),
                ("Transductive_Oracle_Cosine", 4000, mu_xa_or, mu_yi_or),
            ]:
                r = eval_pair(Xa_te, Yi_te, mx, my, ka, ki)
                raw_rows.append({
                    "config": cfg_name, "k_a2i": ka, "k_i2a": ki,
                    "dataset": "Flickr-4000-Test", "regime": regime, "n_cal": n_cal, "seed": seed,
                    **{k: v for k, v in r.items() if not k.startswith("ap_")},
                })
            for n_cal in cal_sizes:
                sub = cal_pool[:n_cal]
                mx, my = Xa_flk[sub].mean(0, keepdims=True), Yi_flk[sub].mean(0, keepdims=True)
                r = eval_pair(Xa_te, Yi_te, mx, my, ka, ki)
                raw_rows.append({
                    "config": cfg_name, "k_a2i": ka, "k_i2a": ki,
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
    for col in df_sum.columns:
        if col.endswith(("_mean", "_std")):
            df_sum[col] = df_sum[col].round(4)
    df_sum.to_csv(OUT_DIR / "v3_calibration_cosine.csv", index=False)

    # AVE-394 & Cross-Domain under plain Cosine
    tr_mask = ave_meta["split"].to_numpy() == "train"
    te_mask = ave_meta["split"].to_numpy() == "test"
    Xa_ave_tr, Yi_ave_tr = Xa_ave[tr_mask], Yi_ave[tr_mask]
    Xa_ave_te, Yi_ave_te = Xa_ave[te_mask], Yi_ave[te_mask]

    ave394_out: dict[str, Any] = {}
    cross_domain_out: dict[str, Any] = {}

    for cfg_name, ka, ki in directional_configs:
        # AVE-394
        r_unc = eval_pair(Xa_ave_te, Yi_ave_te, None, None, ka, ki)
        r_ind = eval_pair(Xa_ave_te, Yi_ave_te, Xa_ave_tr.mean(0, keepdims=True), Yi_ave_tr.mean(0, keepdims=True), ka, ki)
        r_orc = eval_pair(Xa_ave_te, Yi_ave_te, Xa_ave_te.mean(0, keepdims=True), Yi_ave_te.mean(0, keepdims=True), ka, ki)

        def fmt_entry(r: dict[str, Any], ref_unc: dict[str, Any], ref_orc: dict[str, Any]) -> dict[str, Any]:
            return {
                "a2i_r1": round(r["a2i_r1"], 2), "a2i_r5": round(r["a2i_r5"], 2), "a2i_map": round(r["a2i_map"], 2),
                "a2i_gap_l2": round(r["a2i_gap_l2"], 4), "a2i_skew": round(r["a2i_skew"], 2),
                "p_perm_vs_unc_a2i": paired_signflip_pvalue(r["ap_a2i"], ref_unc["ap_a2i"], 10000, 42),
                "p_perm_vs_orc_a2i": paired_signflip_pvalue(r["ap_a2i"], ref_orc["ap_a2i"], 10000, 42),
                "i2a_r1": round(r["i2a_r1"], 2), "i2a_r5": round(r["i2a_r5"], 2), "i2a_map": round(r["i2a_map"], 2),
                "i2a_gap_l2": round(r["i2a_gap_l2"], 4), "i2a_skew": round(r["i2a_skew"], 2),
                "p_perm_vs_unc_i2a": paired_signflip_pvalue(r["ap_i2a"], ref_unc["ap_i2a"], 10000, 42),
                "p_perm_vs_orc_i2a": paired_signflip_pvalue(r["ap_i2a"], ref_orc["ap_i2a"], 10000, 42),
            }

        ave394_out[cfg_name] = {
            "k_a2i": ka, "k_i2a": ki,
            "Uncentered_Cosine": fmt_entry(r_unc, r_unc, r_orc),
            "Inductive_AVE_Train3312_Cosine": fmt_entry(r_ind, r_unc, r_orc),
            "Transductive_Oracle_AVE394_Cosine": fmt_entry(r_orc, r_unc, r_orc),
        }

        # Cross-domain
        cd_cfg: dict[str, Any] = {"k_a2i": ka, "k_i2a": ki}
        for target_name, Xt_ev, Yt_ev, cal_name, Xc_cal, Yc_cal in [
            ("Flickr-5k", Xa_flk, Yi_flk, "AVE-4097", Xa_ave, Yi_ave),
            ("AVE-4097", Xa_ave, Yi_ave, "Flickr-5k", Xa_flk, Yi_flk),
            ("AVE-394", Xa_ave_te, Yi_ave_te, "Flickr-5k", Xa_flk, Yi_flk),
        ]:
            ru = eval_pair(Xt_ev, Yt_ev, None, None, ka, ki)
            rcd = eval_pair(Xt_ev, Yt_ev, Xc_cal.mean(0, keepdims=True), Yc_cal.mean(0, keepdims=True), ka, ki)
            ro = eval_pair(Xt_ev, Yt_ev, Xt_ev.mean(0, keepdims=True), Yt_ev.mean(0, keepdims=True), ka, ki)
            cd_cfg[f"{cal_name}_to_{target_name}"] = {
                "Uncentered_Cosine": fmt_entry(ru, ru, ro),
                "CrossDomain_Cal_Cosine": fmt_entry(rcd, ru, ro),
                "Transductive_Oracle_Cosine": fmt_entry(ro, ru, ro),
            }
        cross_domain_out[cfg_name] = cd_cfg

    cd_json = {
        "ave394_inductive_cosine": ave394_out,
        "cross_domain_cosine": cross_domain_out,
    }
    (OUT_DIR / "v3_cross_domain_cosine.json").write_text(json.dumps(cd_json, indent=2), encoding="utf-8")
    return df_sum, cd_json


def main() -> None:
    print("[v3] Loading cached embeddings...")
    anc = np.load(EMB_DIR / "anchor_embeddings.npz")
    flk = np.load(EMB_DIR / "flickr_embeddings.npz")
    ave = np.load(EMB_DIR / "ave_embeddings.npz")
    ave_meta = pd.read_csv(EMB_DIR / "ave_meta.csv")

    Xt, Yt = anc["X_text"], anc["Y_text"]
    Xa_flk, Yi_flk = flk["X_audio"], flk["Y_image"]
    Xa_ave, Yi_ave = ave["X_audio_full"], ave["Y_image_mean5"]

    mu_Xt, mu_Yt = Xt.mean(0, keepdims=True), Yt.mean(0, keepdims=True)
    Xt_c, Yt_c = Xt - mu_Xt, Yt - mu_Yt
    W_unc_512 = fit_orthogonal_procrustes(Xt, Yt)

    # Part 1
    spectral_out, _, Vx_c, Vy_c = run_part1_anchor_spectral(Xt, Yt)

    # Precompute PCA-OP maps for sweep
    ks_sweep = [16, 32, 64, 96, 128, 160, 192, 256, 320, 384, 512]
    op_maps_c: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in ks_sweep:
        op_maps_c[k] = fit_pca_op_map(Xt_c, Yt_c, Vx_c, Vy_c, k)

    datasets = [("Flickr-5000", Xa_flk, Yi_flk), ("AVE-4097", Xa_ave, Yi_ave)]

    # Part 2
    df_sweep, _ = run_part2_pca_cosine_sweep(datasets, op_maps_c, ks_sweep)

    # Part 3
    main_res = run_part3_main_results(Xt, Yt, Xt_c, Yt_c, Vx_c, Vy_c, W_unc_512, datasets, op_maps_c, spectral_out)

    # Choose directional configs for Part 4: 512-d OP + key anchor-selected directional pairs
    rules = spectral_out["anchor_only_rules"]
    k95_a, k95_i = rules["rule_a_target_cumvar_95pct"]["k_A2I"], rules["rule_a_target_cumvar_95pct"]["k_I2A"]
    kcv_a, kcv_i = rules["rule_b_cv5_anchor_map"]["k_A2I"], rules["rule_b_cv5_anchor_map"]["k_I2A"]
    dir_configs = [
        ("512d_OP", 512, 512),
        ("Dir_PCA_192_512", 192, 512),
    ]
    if (k95_a, k95_i) not in {(512, 512), (192, 512)}:
        dir_configs.append((f"RuleA_95pct_{k95_a}_{k95_i}", k95_a, k95_i))
    if (kcv_a, kcv_i) not in {(512, 512), (192, 512), (k95_a, k95_i)}:
        dir_configs.append((f"RuleB_CV5_{kcv_a}_{kcv_i}", kcv_a, kcv_i))
    for _, ka, ki in dir_configs:
        for k in (ka, ki):
            if k not in op_maps_c:
                op_maps_c[k] = fit_pca_op_map(Xt_c, Yt_c, Vx_c, Vy_c, k)

    # Part 4
    df_cal, cd_json = run_part4_calibration_and_cross_domain(
        Xa_flk, Yi_flk, Xa_ave, Yi_ave, ave_meta, op_maps_c, W_unc_512, dir_configs
    )

    # Print crisp summary
    print("\n" + "=" * 80)
    print("PART 1: ANCHOR-ONLY SPECTRAL & PER-PC ALIGNMENT SUMMARY")
    print("=" * 80)
    print("CLAP text anchors:", spectral_out["clap_text_anchors"])
    print("CLIP text anchors:", spectral_out["clip_text_anchors"])
    print("\nPer-PC Band Summary (Target-space PCs):")
    print(pd.DataFrame(spectral_out["per_pc_band_summary"]).to_string(index=False))
    print("\nAnchor-Only Rules:")
    for rname, rval in spectral_out["anchor_only_rules"].items():
        print(f"  {rname}: k_A2I={rval['k_A2I']}, k_I2A={rval['k_I2A']}")
    print("\n5-Fold CV Anchor Retrieval Sweep (Cosine):")
    print(pd.DataFrame(spectral_out["cv5_anchor_sweep"]).to_string(index=False))

    print("\n" + "=" * 80)
    print("PART 2: PCA SWEEP UNDER PLAIN COSINE SIMILARITY")
    print("=" * 80)
    print(df_sweep.to_string(index=False))

    print("\n" + "=" * 80)
    print("PART 3: MAIN RESULTS TABLE 1 (PLAIN COSINE)")
    print("=" * 80)
    for ds_name, rows in main_res["results"].items():
        print(f"\n--- {ds_name} ---")
        t_rows = []
        for r in rows:
            t_rows.append({
                "variant": r["variant"],
                "a2i_r1": r["a2i_r1"], "a2i_r5": r["a2i_r5"], "a2i_map": f"{r['a2i_map']}±{r['a2i_map_std']}",
                "a2i_skew": r["a2i_skew"], "p_a2i": f"{r['p_perm_a2i_vs_c512']:.4g}",
                "i2a_r1": r["i2a_r1"], "i2a_r5": r["i2a_r5"], "i2a_map": f"{r['i2a_map']}±{r['i2a_map_std']}",
                "i2a_skew": r["i2a_skew"], "p_i2a": f"{r['p_perm_i2a_vs_c512']:.4g}",
                "fit_s": f"{r['cpu_fit_time_sec']['mean_sec']:.3f}±{r['cpu_fit_time_sec']['std_sec']:.3f}",
            })
        print(pd.DataFrame(t_rows).to_string(index=False))

    print("\n" + "=" * 80)
    print("PART 4A: FLICKR-4K (5 SEEDS) INDUCTIVE CALIBRATION (PLAIN COSINE)")
    print("=" * 80)
    print(df_cal[[
        "config", "regime", "n_cal",
        "a2i_map_mean", "a2i_map_std", "a2i_gap_l2_mean", "a2i_skew_mean",
        "i2a_map_mean", "i2a_map_std", "i2a_gap_l2_mean", "i2a_skew_mean",
    ]].to_string(index=False))

    print("\n" + "=" * 80)
    print("PART 4B: AVE-394 & CROSS-DOMAIN CALIBRATION (PLAIN COSINE)")
    print("=" * 80)
    print(json.dumps(cd_json, indent=2))
    print("\n[v3] All done! Saved v3_* files to", OUT_DIR)


if __name__ == "__main__":
    main()
