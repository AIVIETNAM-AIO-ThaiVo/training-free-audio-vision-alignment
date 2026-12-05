from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.procrustes_ablation import (  # noqa: E501
    fit_orthogonal_procrustes,
    fit_pca_basis,
    l2_normalize_rows,
)
from src.run_bidirectional_benchmark import evaluate_bidirectional


def fit_ols(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    W, _, _, _ = np.linalg.lstsq(X64, Y64, rcond=None)
    return W.astype(np.float32)


def participation_ratio(X: np.ndarray) -> float:
    X64 = np.asarray(X, dtype=np.float64)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = s ** 2
    denom = float(np.sum(lam ** 2))
    return float((np.sum(lam) ** 2) / denom) if denom > 0 else 0.0


def evaluate_csls_bidirectional(
    audio_mapped: np.ndarray,
    image_target: np.ndarray,
    name: str,
    k: int = 10,
    audio_cal_mapped: np.ndarray | None = None,
    image_cal_target: np.ndarray | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate bidirectional retrieval with CSLS (K=10).
    If audio_cal_mapped / image_cal_target are provided, neighborhood means r_X(y) and r_Y(x)
    for the non-gallery side use the unlabeled calibration bank (strictly inductive).
    Otherwise uses standard gallery CSLS.
    """
    A = l2_normalize_rows(audio_mapped)
    I = l2_normalize_rows(image_target)
    n = len(A)

    S = A @ I.T  # [N, N] float32

    # r_I(a): mean of top-k similarities of audio a to image gallery (or image cal bank)
    if image_cal_target is not None:
        I_ref = l2_normalize_rows(image_cal_target)
        S_a_ref = A @ I_ref.T
        k_i = min(k, len(I_ref))
        r_I = np.mean(np.partition(S_a_ref, -k_i, axis=1)[:, -k_i:], axis=1)
    else:
        k_i = min(k, n)
        r_I = np.mean(np.partition(S, -k_i, axis=1)[:, -k_i:], axis=1)

    # r_A(i): mean of top-k similarities of image i to audio cal bank (inductive) or audio queries
    if audio_cal_mapped is not None:
        A_ref = l2_normalize_rows(audio_cal_mapped)
        S_i_ref = I @ A_ref.T
        k_a = min(k, len(A_ref))
        r_A = np.mean(np.partition(S_i_ref, -k_a, axis=1)[:, -k_a:], axis=1)
    else:
        k_a = min(k, n)
        r_A = np.mean(np.partition(S.T, -k_a, axis=1)[:, -k_a:], axis=1)

    # Standard cosine ranks (exact self-diagonal extraction)
    diag_cos = np.diag(S)
    ranks_cos_a2i = np.sum(S > diag_cos[:, None], axis=1) + 1
    ranks_cos_i2a = np.sum(S.T > diag_cos[:, None], axis=1) + 1

    # CSLS matrix: 2 * S[a, i] - r_I[a] - r_A[i]
    C = 2.0 * S - r_I[:, None] - r_A[None, :]
    diag_csls = np.diag(C)
    ranks_csls_a2i = np.sum(C > diag_csls[:, None], axis=1) + 1
    ranks_csls_i2a = np.sum(C.T > diag_csls[:, None], axis=1) + 1

    # Hubness skewness (k=10 occurrence counts) for A2I
    def hubness_stats(sim_mat: np.ndarray, kk: int = 10) -> tuple[float, int]:
        top_idx = np.argpartition(sim_mat, -kk, axis=1)[:, -kk:]
        counts = np.bincount(top_idx.ravel(), minlength=sim_mat.shape[1]).astype(np.float64)
        mu = counts.mean()
        std = counts.std()
        skew = float(np.mean(((counts - mu) / std) ** 3)) if std > 1e-12 else 0.0
        return skew, int(counts.max())

    cos_skew_a2i, cos_maxhub_a2i = hubness_stats(S, k)
    csls_skew_a2i, csls_maxhub_a2i = hubness_stats(C, k)
    cos_skew_i2a, cos_maxhub_i2a = hubness_stats(S.T, k)
    csls_skew_i2a, csls_maxhub_i2a = hubness_stats(C.T, k)

    res: dict[str, Any] = {
        "method": name,
        "cos_a2i_r1": float(np.mean(ranks_cos_a2i <= 1)),
        "cos_a2i_r5": float(np.mean(ranks_cos_a2i <= 5)),
        "cos_a2i_map": float(np.mean(1.0 / ranks_cos_a2i)),
        "cos_i2a_r1": float(np.mean(ranks_cos_i2a <= 1)),
        "cos_i2a_r5": float(np.mean(ranks_cos_i2a <= 5)),
        "cos_i2a_map": float(np.mean(1.0 / ranks_cos_i2a)),
        "csls_a2i_r1": float(np.mean(ranks_csls_a2i <= 1)),
        "csls_a2i_r5": float(np.mean(ranks_csls_a2i <= 5)),
        "csls_a2i_map": float(np.mean(1.0 / ranks_csls_a2i)),
        "csls_i2a_r1": float(np.mean(ranks_csls_i2a <= 1)),
        "csls_i2a_r5": float(np.mean(ranks_csls_i2a <= 5)),
        "csls_i2a_map": float(np.mean(1.0 / ranks_csls_i2a)),
        "cos_hub_skew_a2i": cos_skew_a2i,
        "csls_hub_skew_a2i": csls_skew_a2i,
        "cos_max_hub_a2i": cos_maxhub_a2i,
        "csls_max_hub_a2i": csls_maxhub_a2i,
        "cos_hub_skew_i2a": cos_skew_i2a,
        "csls_hub_skew_i2a": csls_skew_i2a,
        "cos_max_hub_i2a": cos_maxhub_i2a,
        "csls_max_hub_i2a": csls_maxhub_i2a,
    }
    if extra:
        res.update(extra)
    return res


def evaluate_category_retrieval(
    audio_mapped: np.ndarray,
    image_target: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Category-level Precision@1, Precision@5, and mAP (28 AVE classes)."""
    A = l2_normalize_rows(audio_mapped)
    I = l2_normalize_rows(image_target)
    S = A @ I.T

    def compute_dir(sim_mat: np.ndarray, q_labels: np.ndarray, g_labels: np.ndarray) -> tuple[float, float, float]:
        n_q = len(q_labels)
        order = np.argsort(-sim_mat, axis=1)
        p1_list = np.empty(n_q, dtype=np.float64)
        p5_list = np.empty(n_q, dtype=np.float64)
        ap_list = np.empty(n_q, dtype=np.float64)
        ranks_1_to_n = np.arange(1, len(g_labels) + 1, dtype=np.float64)
        for i in range(n_q):
            rel = (g_labels[order[i]] == q_labels[i])
            p1_list[i] = float(rel[0])
            p5_list[i] = float(np.mean(rel[:5]))
            n_rel = int(rel.sum())
            if n_rel > 0:
                cum_rel = np.cumsum(rel)
                ap_list[i] = float(np.sum((cum_rel / ranks_1_to_n) * rel) / n_rel)
            else:
                ap_list[i] = 0.0
        return float(p1_list.mean()), float(p5_list.mean()), float(ap_list.mean())

    a2i_p1, a2i_p5, a2i_map = compute_dir(S, labels, labels)
    i2a_p1, i2a_p5, i2a_map = compute_dir(S.T, labels, labels)
    return {
        "cat_a2i_p1": a2i_p1,
        "cat_a2i_p5": a2i_p5,
        "cat_a2i_map": a2i_map,
        "cat_i2a_p1": i2a_p1,
        "cat_i2a_p5": i2a_p5,
        "cat_i2a_map": i2a_map,
    }


def evaluate_zeroshot_classification(
    audio_mapped: np.ndarray,
    cat_text_emb: np.ndarray,
    labels: np.ndarray,
    categories: np.ndarray,
) -> dict[str, float]:
    """Zero-shot 28-class audio classification accuracy against CLIP text prompts."""
    A = l2_normalize_rows(audio_mapped)
    C = l2_normalize_rows(cat_text_emb)
    cat_to_idx = {str(c): i for i, c in enumerate(categories)}
    valid_mask = np.array([str(lbl) in cat_to_idx for lbl in labels], dtype=bool)
    y_true = np.array([cat_to_idx[str(lbl)] for lbl in labels[valid_mask]], dtype=np.int64)
    sims = A[valid_mask] @ C.T
    top1 = np.argmax(sims, axis=1)
    top5 = np.argpartition(sims, -5, axis=1)[:, -5:]
    acc1 = float(np.mean(top1 == y_true))
    acc5 = float(np.mean([y_true[i] in top5[i] for i in range(len(y_true))]))
    return {"zs_top1_acc": acc1, "zs_top5_acc": acc5, "zs_n_eval": int(len(y_true))}


def fit_all_maps(X_text: np.ndarray, Y_text: np.ndarray, pca_ks: list[int]) -> dict[str, Any]:
    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt

    W_op_unc = fit_orthogonal_procrustes(X_text, Y_text)
    W_op_cen = fit_orthogonal_procrustes(Xt_c, Yt_c)
    W_ols_unc = fit_ols(X_text, Y_text)
    W_ols_cen = fit_ols(Xt_c, Yt_c)

    _, _, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_full = Vxt.T.astype(np.float32)
    Vy_full = Vyt.T.astype(np.float32)

    pca_op: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    pca_ols: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in pca_ks:
        Vx = Vx_full[:, :k]
        Vy = Vy_full[:, :k]
        pca_op[k] = (Vx, Vy, fit_orthogonal_procrustes(Xt_c @ Vx, Yt_c @ Vy))
        pca_ols[k] = (Vx, Vy, fit_ols(Xt_c @ Vx, Yt_c @ Vy))

    return {
        "mu_Xt": mu_Xt,
        "mu_Yt": mu_Yt,
        "W_op_unc": W_op_unc,
        "W_op_cen": W_op_cen,
        "W_ols_unc": W_ols_unc,
        "W_ols_cen": W_ols_cen,
        "pca_op": pca_op,
        "pca_ols": pca_ols,
    }


def main() -> None:
    t0 = time.time()
    emb_dir = Path("outputs/embeddings")
    out_dir = Path("outputs/paper_metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    anc = np.load(emb_dir / "anchor_embeddings.npz")
    flk = np.load(emb_dir / "flickr_embeddings.npz")
    ave = np.load(emb_dir / "ave_embeddings.npz")
    ave_meta = pd.read_csv(emb_dir / "ave_meta.csv")

    X_text, Y_text = anc["X_text"], anc["Y_text"]
    Xa_flk, Yi_flk = flk["X_audio"], flk["Y_image"]

    Xa_ave_full = ave["X_audio_full"]
    Xa_ave_ev = ave["X_audio_event"]
    Yi_ave_mid = ave["Y_image_mid"]
    Yi_ave_ev = ave["Y_image_event_mid"]
    Yi_ave_m5 = ave["Y_image_mean5"]
    ave_categories = ave["categories"]
    X_cat_text = ave["X_cat_text"]
    Y_cat_text = ave["Y_cat_text"]
    ave_labels = ave_meta["category"].astype(str).to_numpy()
    ave_splits = ave_meta["split"].astype(str).to_numpy()

    print(
        f"Loaded: anchors={X_text.shape}, flickr={Xa_flk.shape}, "
        f"ave={Xa_ave_full.shape}, categories={len(ave_categories)}"
    )

    pca_ks = [16, 32, 64, 96, 128, 192, 256, 384, 512]
    maps = fit_all_maps(X_text, Y_text, pca_ks)
    mu_Xt, mu_Yt = maps["mu_Xt"], maps["mu_Yt"]

    # =========================================================================
    # 1. AVE FULL BENCHMARK (variants + OLS vs OP + PCA-k + Category + ZS-Cls)
    # =========================================================================
    ave_rows: list[dict[str, Any]] = []

    # 1A. Compare AVE extraction variants on key OP configs
    variants = [
        ("full+mid", Xa_ave_full, Yi_ave_mid),
        ("full+mean5", Xa_ave_full, Yi_ave_m5),
        ("event+event_mid", Xa_ave_ev, Yi_ave_ev),
    ]
    for var_name, Xa_v, Yi_v in variants:
        Xa_c = Xa_v - Xa_v.mean(axis=0, keepdims=True)
        Yi_c = Yi_v - Yi_v.mean(axis=0, keepdims=True)

        # OP 512-d Modality Mean Zero
        ave_rows.append(evaluate_bidirectional(
            Xa_c @ maps["W_op_cen"], Yi_c, f"OP 512-d Modality Zero | {var_name}",
            {"section": "variant_compare", "variant": var_name, "solver": "Orthogonal Procrustes", "centering": "modality_mean_zero", "k": 512},
        ))
        for k in [128, 192]:
            Vx, Vy, Wk = maps["pca_op"][k]
            ave_rows.append(evaluate_bidirectional(
                Xa_c @ Vx @ Wk, Yi_c @ Vy, f"OP PCA-{k} Modality Zero | {var_name}",
                {"section": "variant_compare", "variant": var_name, "solver": "Orthogonal Procrustes", "centering": "modality_mean_kspace", "k": k},
            ))

    # Use primary AVE representation: full+mid (standard single-frame like Flickr) AND full+mean5
    # Run complete OLS vs OP + PCA-k sweep on both full+mid and full+mean5
    for var_name, Xa_v, Yi_v in [("full+mid", Xa_ave_full, Yi_ave_mid), ("full+mean5", Xa_ave_full, Yi_ave_m5)]:
        Xa_c = Xa_v - Xa_v.mean(axis=0, keepdims=True)
        Yi_c = Yi_v - Yi_v.mean(axis=0, keepdims=True)

        for solver_name, W_unc, W_cen, pca_dict in [
            ("OLS", maps["W_ols_unc"], maps["W_ols_cen"], maps["pca_ols"]),
            ("Orthogonal Procrustes", maps["W_op_unc"], maps["W_op_cen"], maps["pca_op"]),
        ]:
            ave_rows.append(evaluate_bidirectional(
                Xa_v @ W_unc, Yi_v, f"{solver_name} | Uncentered (512d) | {var_name}",
                {"section": "full_sweep", "variant": var_name, "solver": solver_name, "centering": "uncentered", "k": 512},
            ))
            ave_rows.append(evaluate_bidirectional(
                (Xa_v - mu_Xt) @ W_cen + mu_Yt, Yi_v, f"{solver_name} | Anchor Mean (512d) | {var_name}",
                {"section": "full_sweep", "variant": var_name, "solver": solver_name, "centering": "anchor_mean", "k": 512},
            ))
            ave_rows.append(evaluate_bidirectional(
                Xa_c @ W_cen, Yi_c, f"{solver_name} | Modality Mean Zero (512d) | {var_name}",
                {"section": "full_sweep", "variant": var_name, "solver": solver_name, "centering": "modality_mean_zero", "k": 512},
            ))
            for k in pca_ks:
                Vx, Vy, Wk = pca_dict[k]
                ave_rows.append(evaluate_bidirectional(
                    Xa_c @ Vx @ Wk, Yi_c @ Vy, f"{solver_name} | PCA-{k} (k-space) | {var_name}",
                    {"section": "pca_sweep", "variant": var_name, "solver": solver_name, "centering": "modality_mean_kspace", "k": k},
                ))

    df_ave = pd.DataFrame(ave_rows)
    df_ave.to_csv(out_dir / "ave_benchmark_full.csv", index=False)
    print(f"[1/5] Saved ave_benchmark_full.csv ({len(df_ave)} rows, {time.time() - t0:.1f}s)")

    # 1B. AVE 28-Class Category-Level Retrieval & Zero-Shot Classification
    cat_rows: list[dict[str, Any]] = []
    for var_name, Xa_v, Yi_v in [("full+mid", Xa_ave_full, Yi_ave_mid), ("full+mean5", Xa_ave_full, Yi_ave_m5)]:
        Xa_c = Xa_v - Xa_v.mean(axis=0, keepdims=True)
        Yi_c = Yi_v - Yi_v.mean(axis=0, keepdims=True)
        Y_cat_c = Y_cat_text - mu_Yt

        configs_cat = [
            ("OP 512-d Uncentered", Xa_v @ maps["W_op_unc"], Yi_v, Y_cat_text),
            ("OP 512-d Anchor Mean", (Xa_v - mu_Xt) @ maps["W_op_cen"] + mu_Yt, Yi_v, Y_cat_text),
            ("OP 512-d Modality Zero", Xa_c @ maps["W_op_cen"], Yi_c, Y_cat_c),
        ]
        for k in [128, 192]:
            Vx, Vy, Wk = maps["pca_op"][k]
            configs_cat.append((f"OP PCA-{k} Modality Zero", Xa_c @ Vx @ Wk, Yi_c @ Vy, Y_cat_c @ Vy))

        for cfg_name, A_m, I_t, C_t in configs_cat:
            cat_ret = evaluate_category_retrieval(A_m, I_t, ave_labels)
            zs_cls = evaluate_zeroshot_classification(A_m, C_t, ave_labels, ave_categories)
            cat_rows.append({
                "variant": var_name,
                "config": cfg_name,
                **cat_ret,
                **zs_cls,
            })

    # Also native CLAP Audio -> CLAP Text zero-shot classification reference (upper bound)
    zs_clap_native = evaluate_zeroshot_classification(Xa_ave_full, X_cat_text, ave_labels, ave_categories)
    zs_clip_native = evaluate_zeroshot_classification(Yi_ave_mid, Y_cat_text, ave_labels, ave_categories)
    cat_rows.append({"variant": "native_ref", "config": "CLAP Audio -> CLAP Text (Native Upper Bound)", **zs_clap_native})
    cat_rows.append({"variant": "native_ref", "config": "CLIP Image (mid) -> CLIP Text (Native Ref)", **zs_clip_native})

    df_cat = pd.DataFrame(cat_rows)
    df_cat.to_csv(out_dir / "ave_category_and_zeroshot.csv", index=False)
    print(f"[1B/5] Saved ave_category_and_zeroshot.csv ({time.time() - t0:.1f}s)")

    # =========================================================================
    # 2. AVE OFFICIAL SPLIT INDUCTIVE TEST (train/val -> test)
    # =========================================================================
    split_rows: list[dict[str, Any]] = []
    train_mask = ave_splits == "train"
    val_mask = ave_splits == "val"
    test_mask = ave_splits == "test"
    print(f"AVE official splits: train={train_mask.sum()}, val={val_mask.sum()}, test={test_mask.sum()}")

    for var_name, Xa_v, Yi_v in [("full+mid", Xa_ave_full, Yi_ave_mid), ("full+mean5", Xa_ave_full, Yi_ave_m5)]:
        Xa_tr, Yi_tr = Xa_v[train_mask], Yi_v[train_mask]
        Xa_va, Yi_va = Xa_v[val_mask], Yi_v[val_mask]
        Xa_te, Yi_te = Xa_v[test_mask], Yi_v[test_mask]
        n_te = int(test_mask.sum())

        # Baselines on test
        for solver_name, W_unc, W_cen in [
            ("OLS", maps["W_ols_unc"], maps["W_ols_cen"]),
            ("Orthogonal Procrustes", maps["W_op_unc"], maps["W_op_cen"]),
        ]:
            split_rows.append(evaluate_bidirectional(
                Xa_te @ W_unc, Yi_te, f"{solver_name} 512d | uncentered",
                {"variant": var_name, "solver": solver_name, "arch": "512d", "regime": "baseline_uncentered", "n_cal": 0, "n_test": n_te},
            ))
            split_rows.append(evaluate_bidirectional(
                (Xa_te - mu_Xt) @ W_cen + mu_Yt, Yi_te, f"{solver_name} 512d | anchor_mean",
                {"variant": var_name, "solver": solver_name, "arch": "512d", "regime": "baseline_anchor_mean", "n_cal": 0, "n_test": n_te},
            ))

        cal_sources = [
            ("inductive_train_to_test", Xa_tr.mean(axis=0, keepdims=True), Yi_tr.mean(axis=0, keepdims=True), int(train_mask.sum())),
            ("inductive_val_to_test", Xa_va.mean(axis=0, keepdims=True), Yi_va.mean(axis=0, keepdims=True), int(val_mask.sum())),
            ("inductive_flickr_to_ave_test", Xa_flk.mean(axis=0, keepdims=True), Yi_flk.mean(axis=0, keepdims=True), int(len(Xa_flk))),
            ("transductive_oracle_test", Xa_te.mean(axis=0, keepdims=True), Yi_te.mean(axis=0, keepdims=True), n_te),
        ]
        for reg_name, mu_a, mu_i, n_cal in cal_sources:
            Xa_te_c = Xa_te - mu_a
            Yi_te_c = Yi_te - mu_i
            for solver_name, W_cen, pca_dict in [
                ("OLS", maps["W_ols_cen"], maps["pca_ols"]),
                ("Orthogonal Procrustes", maps["W_op_cen"], maps["pca_op"]),
            ]:
                split_rows.append(evaluate_bidirectional(
                    Xa_te_c @ W_cen, Yi_te_c, f"{solver_name} 512d | {reg_name}",
                    {"variant": var_name, "solver": solver_name, "arch": "512d", "regime": reg_name, "n_cal": n_cal, "n_test": n_te},
                ))
                for k in [128, 192]:
                    Vx, Vy, Wk = pca_dict[k]
                    split_rows.append(evaluate_bidirectional(
                        Xa_te_c @ Vx @ Wk, Yi_te_c @ Vy, f"{solver_name} PCA-{k} | {reg_name}",
                        {"variant": var_name, "solver": solver_name, "arch": f"pca{k}", "regime": reg_name, "n_cal": n_cal, "n_test": n_te},
                    ))

    df_split = pd.DataFrame(split_rows)
    df_split.to_csv(out_dir / "ave_split_inductive.csv", index=False)
    print(f"[2/5] Saved ave_split_inductive.csv ({len(df_split)} rows, {time.time() - t0:.1f}s)")

    # =========================================================================
    # 3. CROSS-DATASET CENTROID GEOMETRY & INDUCTIVE CALIBRATION (Flickr <-> AVE)
    # =========================================================================
    def vec_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        a1 = a.ravel().astype(np.float64)
        b1 = b.ravel().astype(np.float64)
        na = float(np.linalg.norm(a1))
        nb = float(np.linalg.norm(b1))
        cos = float(np.dot(a1, b1) / max(na * nb, 1e-12))
        l2 = float(np.linalg.norm(a1 - b1))
        return {"cos_sim": cos, "l2_dist": l2, "norm_a": na, "norm_b": nb}

    mu_Xa_flk = Xa_flk.mean(axis=0, keepdims=True)
    mu_Yi_flk = Yi_flk.mean(axis=0, keepdims=True)
    mu_Xa_ave = Xa_ave_full.mean(axis=0, keepdims=True)
    mu_Yi_ave_mid = Yi_ave_mid.mean(axis=0, keepdims=True)
    mu_Yi_ave_m5 = Yi_ave_m5.mean(axis=0, keepdims=True)

    geom = {
        "clap_audio_centroids": {
            "flickr_vs_ave_full": vec_stats(mu_Xa_flk, mu_Xa_ave),
            "flickr_vs_text_anchors": vec_stats(mu_Xa_flk, mu_Xt),
            "ave_full_vs_text_anchors": vec_stats(mu_Xa_ave, mu_Xt),
        },
        "clip_image_centroids": {
            "flickr_vs_ave_mid": vec_stats(mu_Yi_flk, mu_Yi_ave_mid),
            "flickr_vs_ave_mean5": vec_stats(mu_Yi_flk, mu_Yi_ave_m5),
            "flickr_vs_text_anchors": vec_stats(mu_Yi_flk, mu_Yt),
            "ave_mid_vs_text_anchors": vec_stats(mu_Yi_ave_mid, mu_Yt),
            "ave_mean5_vs_text_anchors": vec_stats(mu_Yi_ave_m5, mu_Yt),
        },
        "effective_rank_pr": {
            "clap_text_anchors": participation_ratio(X_text),
            "clip_text_anchors": participation_ratio(Y_text),
            "clap_flickr_audio": participation_ratio(Xa_flk),
            "clip_flickr_image": participation_ratio(Yi_flk),
            "clap_ave_audio_full": participation_ratio(Xa_ave_full),
            "clip_ave_image_mid": participation_ratio(Yi_ave_mid),
            "clip_ave_image_mean5": participation_ratio(Yi_ave_m5),
        },
        "n_samples": {
            "anchors": int(len(X_text)),
            "flickr": int(len(Xa_flk)),
            "ave": int(len(Xa_ave_full)),
        },
    }
    (out_dir / "cross_dataset_centroid_geometry.json").write_text(
        json.dumps(geom, indent=2), encoding="utf-8"
    )
    print(f"[3A/5] Saved cross_dataset_centroid_geometry.json")

    cross_rows: list[dict[str, Any]] = []
    directions = [
        ("Flickr->AVE (full+mid)", Xa_ave_full, Yi_ave_mid, mu_Xa_flk, mu_Yi_flk, mu_Xa_ave, mu_Yi_ave_mid),
        ("Flickr->AVE (full+mean5)", Xa_ave_full, Yi_ave_m5, mu_Xa_flk, mu_Yi_flk, mu_Xa_ave, mu_Yi_ave_m5),
        ("AVE(mid)->Flickr", Xa_flk, Yi_flk, mu_Xa_ave, mu_Yi_ave_mid, mu_Xa_flk, mu_Yi_flk),
        ("AVE(mean5)->Flickr", Xa_flk, Yi_flk, mu_Xa_ave, mu_Yi_ave_m5, mu_Xa_flk, mu_Yi_flk),
    ]

    for dir_name, Xa_tgt, Yi_tgt, mu_a_src, mu_i_src, mu_a_indom, mu_i_indom in directions:
        n_gal = int(len(Xa_tgt))
        for solver_name, W_unc, W_cen, pca_dict in [
            ("OLS", maps["W_ols_unc"], maps["W_ols_cen"], maps["pca_ols"]),
            ("Orthogonal Procrustes", maps["W_op_unc"], maps["W_op_cen"], maps["pca_op"]),
        ]:
            # Baselines (512-d)
            cross_rows.append(evaluate_bidirectional(
                Xa_tgt @ W_unc, Yi_tgt, f"{dir_name} | {solver_name} 512d | uncentered",
                {"direction": dir_name, "solver": solver_name, "arch": "512d", "regime": "uncentered", "n_gallery": n_gal},
            ))
            cross_rows.append(evaluate_bidirectional(
                (Xa_tgt - mu_Xt) @ W_cen + mu_Yt, Yi_tgt, f"{dir_name} | {solver_name} 512d | anchor_mean",
                {"direction": dir_name, "solver": solver_name, "arch": "512d", "regime": "anchor_mean", "n_gallery": n_gal},
            ))
            # Cross-dataset inductive vs In-domain
            for reg_name, mu_a, mu_i in [
                ("cross_dataset_inductive", mu_a_src, mu_i_src),
                ("in_domain_centroids", mu_a_indom, mu_i_indom),
            ]:
                Xa_c = Xa_tgt - mu_a
                Yi_c = Yi_tgt - mu_i
                cross_rows.append(evaluate_bidirectional(
                    Xa_c @ W_cen, Yi_c, f"{dir_name} | {solver_name} 512d | {reg_name}",
                    {"direction": dir_name, "solver": solver_name, "arch": "512d", "regime": reg_name, "n_gallery": n_gal},
                ))
                for k in [128, 192]:
                    Vx, Vy, Wk = pca_dict[k]
                    cross_rows.append(evaluate_bidirectional(
                        Xa_c @ Vx @ Wk, Yi_c @ Vy, f"{dir_name} | {solver_name} PCA-{k} | {reg_name}",
                        {"direction": dir_name, "solver": solver_name, "arch": f"pca{k}", "regime": reg_name, "n_gallery": n_gal},
                    ))

    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(out_dir / "cross_dataset_inductive.csv", index=False)
    print(f"[3B/5] Saved cross_dataset_inductive.csv ({len(df_cross)} rows, {time.time() - t0:.1f}s)")

    # =========================================================================
    # 4. CROSS-DATASET FEW-SHOT ADAPTATION CURVE (N_target in [0..1000], 5 seeds)
    # =========================================================================
    seeds = [42, 123, 2026, 7, 99]
    n_targets = [0, 5, 10, 25, 50, 100, 250, 1000]
    prior_weight = 50.0  # Bayesian shrinkage weight on source-dataset centroid
    fewshot_raw: list[dict[str, Any]] = []

    fs_directions = [
        ("Flickr->AVE (full+mid)", Xa_ave_full, Yi_ave_mid, mu_Xa_flk, mu_Yi_flk),
        ("AVE(mid)->Flickr", Xa_flk, Yi_flk, mu_Xa_ave, mu_Yi_ave_mid),
    ]
    for dir_name, Xa_tgt, Yi_tgt, mu_a_src, mu_i_src in fs_directions:
        n_tot = len(Xa_tgt)
        for seed in seeds:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n_tot)
            cal_pool = perm[:1000]
            test_idx = perm[1000:]
            Xa_te, Yi_te = Xa_tgt[test_idx], Yi_tgt[test_idx]
            n_te = len(test_idx)

            for n_t in n_targets:
                if n_t == 0:
                    est_list = [("cross_dataset_prior_blend", mu_a_src, mu_i_src)]
                else:
                    sub_idx = cal_pool[:n_t]
                    mu_a_t = Xa_tgt[sub_idx].mean(axis=0, keepdims=True)
                    mu_i_t = Yi_tgt[sub_idx].mean(axis=0, keepdims=True)
                    w_t = n_t / (n_t + prior_weight)
                    mu_a_blend = w_t * mu_a_t + (1.0 - w_t) * mu_a_src
                    mu_i_blend = w_t * mu_i_t + (1.0 - w_t) * mu_i_src
                    est_list = [
                        ("pure_target_fewshot", mu_a_t, mu_i_t),
                        ("cross_dataset_prior_blend", mu_a_blend, mu_i_blend),
                    ]

                for est_mode, mu_a, mu_i in est_list:
                    Xa_c = Xa_te - mu_a
                    Yi_c = Yi_te - mu_i
                    # OP 512-d & OP PCA-128
                    fewshot_raw.append(evaluate_bidirectional(
                        Xa_c @ maps["W_op_cen"], Yi_c, f"{dir_name} | OP 512d | {est_mode} | N={n_t}",
                        {"direction": dir_name, "arch": "512d", "estimator": est_mode, "n_target": n_t, "seed": seed, "n_test": n_te},
                    ))
                    Vx, Vy, Wk = maps["pca_op"][128]
                    fewshot_raw.append(evaluate_bidirectional(
                        Xa_c @ Vx @ Wk, Yi_c @ Vy, f"{dir_name} | OP PCA-128 | {est_mode} | N={n_t}",
                        {"direction": dir_name, "arch": "pca128", "estimator": est_mode, "n_target": n_t, "seed": seed, "n_test": n_te},
                    ))

    df_fs_raw = pd.DataFrame(fewshot_raw)
    mcols = ["a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]
    df_fs = df_fs_raw.groupby(["direction", "arch", "estimator", "n_target", "n_test"], as_index=False)[mcols].agg(["mean", "std"])
    df_fs.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in df_fs.columns.to_flat_index()]
    df_fs.to_csv(out_dir / "cross_dataset_fewshot_curve.csv", index=False)
    print(f"[4/5] Saved cross_dataset_fewshot_curve.csv ({len(df_fs)} rows, {time.time() - t0:.1f}s)")

    # =========================================================================
    # 5. INDUCTIVE CSLS (K=10) & HUBNESS ON FLICKR AND AVE
    # =========================================================================
    csls_rows: list[dict[str, Any]] = []

    def run_csls_suite(
        dataset_label: str,
        Xa_eval: np.ndarray,
        Yi_eval: np.ndarray,
        mu_a: np.ndarray,
        mu_i: np.ndarray,
        Xa_cal_bank: np.ndarray | None,
        Yi_cal_bank: np.ndarray | None,
        csls_mode: str,
    ) -> None:
        Xa_c = Xa_eval - mu_a
        Yi_c = Yi_eval - mu_i
        Xa_cal_c = (Xa_cal_bank - mu_a) if Xa_cal_bank is not None else None
        Yi_cal_c = (Yi_cal_bank - mu_i) if Yi_cal_bank is not None else None

        # OP 512-d
        A_m = Xa_c @ maps["W_op_cen"]
        I_t = Yi_c
        A_cal = (Xa_cal_c @ maps["W_op_cen"]) if Xa_cal_c is not None else None
        I_cal = Yi_cal_c
        csls_rows.append(evaluate_csls_bidirectional(
            A_m, I_t, f"{dataset_label} | OP 512-d | {csls_mode}", k=10,
            audio_cal_mapped=A_cal, image_cal_target=I_cal,
            extra={"dataset": dataset_label, "arch": "512d", "csls_mode": csls_mode, "n_gallery": int(len(Xa_eval))},
        ))
        # OP PCA-128 & PCA-192
        for k_pca in [128, 192]:
            Vx, Vy, Wk = maps["pca_op"][k_pca]
            A_m = Xa_c @ Vx @ Wk
            I_t = Yi_c @ Vy
            A_cal = (Xa_cal_c @ Vx @ Wk) if Xa_cal_c is not None else None
            I_cal = (Yi_cal_c @ Vy) if Yi_cal_c is not None else None
            csls_rows.append(evaluate_csls_bidirectional(
                A_m, I_t, f"{dataset_label} | OP PCA-{k_pca} | {csls_mode}", k=10,
                audio_cal_mapped=A_cal, image_cal_target=I_cal,
                extra={"dataset": dataset_label, "arch": f"pca{k_pca}", "csls_mode": csls_mode, "n_gallery": int(len(Xa_eval))},
            ))

    # 5A. Flickr Full 5,000 (Gallery CSLS + Cross-Dataset Inductive CSLS using AVE bank)
    run_csls_suite("Flickr (5000)", Xa_flk, Yi_flk, mu_Xa_flk, mu_Yi_flk, None, None, "gallery_csls_k10")
    run_csls_suite("Flickr (5000)", Xa_flk, Yi_flk, mu_Xa_ave, mu_Yi_ave_mid, Xa_ave_full, Yi_ave_mid, "cross_dataset_inductive_csls_k10")

    # 5B. Flickr 1,000 Cal / 4,000 Test (Seed 42 Inductive CSLS using 1,000 Cal bank)
    rng42 = np.random.default_rng(42)
    perm42 = rng42.permutation(len(Xa_flk))
    f_cal, f_te = perm42[:1000], perm42[1000:]
    mu_fa_cal = Xa_flk[f_cal].mean(axis=0, keepdims=True)
    mu_fi_cal = Yi_flk[f_cal].mean(axis=0, keepdims=True)
    run_csls_suite("Flickr (4000 test, seed=42)", Xa_flk[f_te], Yi_flk[f_te], mu_fa_cal, mu_fi_cal, Xa_flk[f_cal], Yi_flk[f_cal], "inductive_cal1000_csls_k10")
    run_csls_suite("Flickr (4000 test, seed=42)", Xa_flk[f_te], Yi_flk[f_te], mu_fa_cal, mu_fi_cal, None, None, "gallery_cal1000_csls_k10")

    # 5C. AVE Full ~4,097 (Gallery CSLS + Cross-Dataset Inductive CSLS using Flickr bank)
    run_csls_suite("AVE full+mid (all)", Xa_ave_full, Yi_ave_mid, mu_Xa_ave, mu_Yi_ave_mid, None, None, "gallery_csls_k10")
    run_csls_suite("AVE full+mid (all)", Xa_ave_full, Yi_ave_mid, mu_Xa_flk, mu_Yi_flk, Xa_flk, Yi_flk, "cross_dataset_inductive_csls_k10")
    run_csls_suite("AVE full+mean5 (all)", Xa_ave_full, Yi_ave_m5, mu_Xa_ave, mu_Yi_ave_m5, None, None, "gallery_csls_k10")
    run_csls_suite("AVE full+mean5 (all)", Xa_ave_full, Yi_ave_m5, mu_Xa_flk, mu_Yi_flk, Xa_flk, Yi_flk, "cross_dataset_inductive_csls_k10")

    # 5D. AVE Official Split (train -> test Inductive CSLS)
    mu_at_tr = Xa_ave_full[train_mask].mean(axis=0, keepdims=True)
    mu_it_tr = Yi_ave_mid[train_mask].mean(axis=0, keepdims=True)
    run_csls_suite("AVE test (402, full+mid)", Xa_ave_full[test_mask], Yi_ave_mid[test_mask], mu_at_tr, mu_it_tr, Xa_ave_full[train_mask], Yi_ave_mid[train_mask], "inductive_train_csls_k10")

    df_csls = pd.DataFrame(csls_rows)
    df_csls.to_csv(out_dir / "csls_hubness_results.csv", index=False)
    print(f"[5/5] Saved csls_hubness_results.csv ({len(df_csls)} rows, {time.time() - t0:.1f}s)")
    print("\nAll AVE + Cross-Dataset + CSLS benchmarks completed successfully.")


if __name__ == "__main__":
    main()
