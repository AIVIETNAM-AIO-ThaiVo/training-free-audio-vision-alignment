from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def fit_orthogonal_procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Solve min_W ||X W - Y||_F s.t. W^T W = I."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    U, _, Vt = np.linalg.svd(X64.T @ Y64, full_matrices=False)
    return (U @ Vt).astype(np.float32)


def shrinkage_cov(X_centered: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Regularized covariance: (1 - alpha) * Sigma + alpha * (tr(Sigma)/d) * I."""
    X64 = np.asarray(X_centered, dtype=np.float64)
    n, d = X64.shape
    cov = (X64.T @ X64) / max(n - 1, 1)
    trace_scale = np.trace(cov) / d
    return (1.0 - alpha) * cov + alpha * trace_scale * np.eye(d, dtype=np.float64)


def sym_matrix_power(M: np.ndarray, power: float, eps: float = 1e-6) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(M)
    eigvals = np.maximum(eigvals, eps)
    return ((eigvecs * (eigvals ** power)) @ eigvecs.T).astype(np.float32)


def fit_pca_basis(X_centered: np.ndarray, k: int) -> np.ndarray:
    """Return top-k right singular vectors V_k of shape [D, k]."""
    X64 = np.asarray(X_centered, dtype=np.float64)
    _, _, Vt = np.linalg.svd(X64, full_matrices=False)
    return Vt[:k].T.astype(np.float32)


def evaluate_retrieval(
    pred: np.ndarray,
    target: np.ndarray,
    name: str,
    extra: dict[str, Any] | None = None,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate Audio -> Image retrieval on N matched pairs."""
    pred_f = np.asarray(pred, dtype=np.float32)
    target_f = np.asarray(target, dtype=np.float32)
    mse = float(np.mean((pred_f - target_f) ** 2))

    P = l2_normalize_rows(pred_f)
    T = l2_normalize_rows(target_f)
    n = len(P)

    diag_cos = np.sum(P * T, axis=1)
    ranks = np.empty(n, dtype=np.int32)

    # Batched exact rank computation (matches standard tie-breaking)
    T_t = T.T
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        row_idx = np.arange(end - start)
        col_idx = np.arange(start, end)
        sims = P[start:end] @ T_t  # [B, N]
        pos_scores = sims[row_idx, col_idx][:, None]
        # Number of items strictly greater + 1
        ranks[start:end] = np.sum(sims > pos_scores, axis=1) + 1

    result: dict[str, Any] = {
        "method": name,
        "mse": mse,
        "mean_cosine": float(np.mean(diag_cos)),
        "median_cosine": float(np.median(diag_cos)),
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "recall_at_10": float(np.mean(ranks <= 10)),
        "recall_at_50": float(np.mean(ranks <= 50)),
        "mrr": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
    }
    if extra:
        result.update(extra)
    return result


def run_moment_ablations(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Ablation 1: Centering (none / anchor-mean / modality-mean) and
    2nd-moment alignment (Whitening & CORAL) with Orthogonal Procrustes.
    """
    rows: list[dict[str, Any]] = []
    saved_preds: dict[str, np.ndarray] = {}

    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)

    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt
    Xa_c_mod = X_audio - mu_Xa
    Yi_c_mod = Y_image - mu_Yi

    # 1. Uncentered Procrustes
    W_unc = fit_orthogonal_procrustes(X_text, Y_text)
    pred_unc = X_audio @ W_unc
    rows.append(evaluate_retrieval(
        pred_unc, Y_image, "Procrustes (Uncentered)",
        {"family": "1_centering", "centering": "none", "second_moment": "none", "alpha": np.nan},
    ))
    saved_preds["uncentered"] = pred_unc

    # 2. Centered Procrustes (anchor mean — exact baseline from previous notebook)
    W_cen = fit_orthogonal_procrustes(Xt_c, Yt_c)
    pred_cen_anc = (X_audio - mu_Xt) @ W_cen + mu_Yt
    rows.append(evaluate_retrieval(
        pred_cen_anc, Y_image, "Procrustes (Centered: Anchor Mean)",
        {"family": "1_centering", "centering": "anchor_mean", "second_moment": "none", "alpha": np.nan},
    ))
    saved_preds["centered_anchor"] = pred_cen_anc

    # 3. Centered Procrustes (modality mean — removes modality gap in 1st moment)
    # Compare centered mapped audio against centered CLIP image (and also shifted to mu_Yi)
    pred_cen_mod_zero = Xa_c_mod @ W_cen
    rows.append(evaluate_retrieval(
        pred_cen_mod_zero, Yi_c_mod, "Procrustes (Centered: Modality Mean, Centered Space)",
        {"family": "1_centering", "centering": "modality_mean_zero", "second_moment": "none", "alpha": np.nan},
    ))
    pred_cen_mod_readd = Xa_c_mod @ W_cen + mu_Yi
    rows.append(evaluate_retrieval(
        pred_cen_mod_readd, Y_image, "Procrustes (Centered: Modality Mean + Image Mean)",
        {"family": "1_centering", "centering": "modality_mean_readd", "second_moment": "none", "alpha": np.nan},
    ))
    saved_preds["centered_modality_zero"] = pred_cen_mod_zero
    saved_preds["centered_modality_readd"] = pred_cen_mod_readd

    # 4. Second-moment alignment: Whitening & CORAL across shrinkage alphas
    for alpha in [0.01, 0.05, 0.1, 0.2, 0.5]:
        C_Xt = shrinkage_cov(Xt_c, alpha=alpha)
        C_Yt = shrinkage_cov(Yt_c, alpha=alpha)
        C_Xa = shrinkage_cov(Xa_c_mod, alpha=alpha)
        C_Yi = shrinkage_cov(Yi_c_mod, alpha=alpha)

        W_inv_Xt = sym_matrix_power(C_Xt, -0.5)
        W_inv_Yt = sym_matrix_power(C_Yt, -0.5)
        W_pos_Yt = sym_matrix_power(C_Yt, 0.5)

        W_inv_Xa = sym_matrix_power(C_Xa, -0.5)
        W_inv_Yi = sym_matrix_power(C_Yi, -0.5)
        W_pos_Yi = sym_matrix_power(C_Yi, 0.5)

        # Fit Procrustes in ZCA-whitened anchor space
        Xt_w = Xt_c @ W_inv_Xt
        Yt_w = Yt_c @ W_inv_Yt
        W_white = fit_orthogonal_procrustes(Xt_w, Yt_w)

        # 4a. Whitening-Procrustes (Anchor stats, evaluated in whitened space)
        pred_w_anc = (X_audio - mu_Xt) @ W_inv_Xt @ W_white
        tgt_w_anc = (Y_image - mu_Yt) @ W_inv_Yt
        rows.append(evaluate_retrieval(
            pred_w_anc, tgt_w_anc, f"Whitening+Procrustes (Anchor stats, a={alpha})",
            {"family": "2_whitening_anchor", "centering": "anchor_mean", "second_moment": "whitening_anchor", "alpha": alpha},
        ))

        # 4b. CORAL-Procrustes (Anchor stats: whiten by C_Xt, rotate W_white, recolor by C_Yt + mu_Yt)
        pred_coral_anc = pred_w_anc @ W_pos_Yt + mu_Yt
        rows.append(evaluate_retrieval(
            pred_coral_anc, Y_image, f"CORAL+Procrustes (Anchor stats, a={alpha})",
            {"family": "3_coral_anchor", "centering": "anchor_mean", "second_moment": "coral_anchor", "alpha": alpha},
        ))

        # 4c. Whitening-Procrustes (Modality stats: whiten audio by C_Xa, image by C_Yi, rotate by W_white)
        pred_w_mod = Xa_c_mod @ W_inv_Xa @ W_white
        tgt_w_mod = Yi_c_mod @ W_inv_Yi
        rows.append(evaluate_retrieval(
            pred_w_mod, tgt_w_mod, f"Whitening+Procrustes (Modality stats, a={alpha})",
            {"family": "4_whitening_modality", "centering": "modality_mean", "second_moment": "whitening_modality", "alpha": alpha},
        ))

        # 4d. CORAL-Procrustes (Modality stats: whiten audio by C_Xa, rotate W_white, recolor by C_Yi + mu_Yi)
        pred_coral_mod = pred_w_mod @ W_pos_Yi + mu_Yi
        rows.append(evaluate_retrieval(
            pred_coral_mod, Y_image, f"CORAL+Procrustes (Modality stats, a={alpha})",
            {"family": "5_coral_modality", "centering": "modality_mean", "second_moment": "coral_modality", "alpha": alpha},
        ))

        if alpha == 0.1:
            saved_preds["coral_modality_a01"] = pred_coral_mod
            saved_preds["whitening_modality_a01"] = pred_w_mod
            saved_preds["whitening_modality_a01_tgt"] = tgt_w_mod

    df = pd.DataFrame(rows)
    return df, saved_preds


def run_pca_k_ablations(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    k_values: list[int] | None = None,
) -> pd.DataFrame:
    """
    Ablation 2: PCA k-dimensional subspace Procrustes.
    Tests anchor-mean centered, modality-mean centered, and PCA-whitened Procrustes.
    """
    if k_values is None:
        k_values = [16, 32, 64, 96, 128, 192, 256, 384, 512]

    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)

    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt
    Xa_c_anc = X_audio - mu_Xt
    Xa_c_mod = X_audio - mu_Xa
    Yi_c_mod = Y_image - mu_Yi

    # Full SVD once for efficiency
    _, Sx, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, Sy, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_full = Vxt.T.astype(np.float32)
    Vy_full = Vyt.T.astype(np.float32)

    var_x = (Sx ** 2) / np.sum(Sx ** 2)
    var_y = (Sy ** 2) / np.sum(Sy ** 2)

    rows: list[dict[str, Any]] = []
    for k in k_values:
        Vx = Vx_full[:, :k]
        Vy = Vy_full[:, :k]
        ev_x = float(np.sum(var_x[:k]))
        ev_y = float(np.sum(var_y[:k]))

        Xk = Xt_c @ Vx
        Yk = Yt_c @ Vy
        Wk = fit_orthogonal_procrustes(Xk, Yk)

        # Variant A: Anchor-mean centering, reconstructed to 512-d + mu_Yt
        pred_anc_512 = (Xa_c_anc @ Vx @ Wk) @ Vy.T + mu_Yt
        rows.append(evaluate_retrieval(
            pred_anc_512, Y_image, f"PCA-{k} Procrustes (Anchor Mean)",
            {"variant": "pca_anchor_mean", "k": k, "ev_x": ev_x, "ev_y": ev_y},
        ))

        # Variant B: Modality-mean centering, evaluated directly in k-dim target PCA space
        pred_mod_k = Xa_c_mod @ Vx @ Wk
        tgt_mod_k = Yi_c_mod @ Vy
        rows.append(evaluate_retrieval(
            pred_mod_k, tgt_mod_k, f"PCA-{k} Procrustes (Modality Mean, k-space)",
            {"variant": "pca_modality_mean_kspace", "k": k, "ev_x": ev_x, "ev_y": ev_y},
        ))

        # Variant C: PCA-k + Whitening (Modality stats) + Procrustes in k-space
        C_Xk = shrinkage_cov(Xk, alpha=0.05)
        C_Yk = shrinkage_cov(Yk, alpha=0.05)
        W_wk = fit_orthogonal_procrustes(
            Xk @ sym_matrix_power(C_Xk, -0.5),
            Yk @ sym_matrix_power(C_Yk, -0.5),
        )
        C_Xak = shrinkage_cov(Xa_c_mod @ Vx, alpha=0.05)
        C_Yik = shrinkage_cov(Yi_c_mod @ Vy, alpha=0.05)
        pred_wk = (Xa_c_mod @ Vx) @ sym_matrix_power(C_Xak, -0.5) @ W_wk
        tgt_wk = (Yi_c_mod @ Vy) @ sym_matrix_power(C_Yik, -0.5)
        rows.append(evaluate_retrieval(
            pred_wk, tgt_wk, f"PCA-{k} + Whitening Procrustes (Modality stats)",
            {"variant": "pca_whitening_modality", "k": k, "ev_x": ev_x, "ev_y": ev_y},
        ))

    return pd.DataFrame(rows)


def run_anchor_count_ablations(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    n_values: list[int] | None = None,
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """
    Ablation 3: Number of anchor sentences N (basic anchor set).
    Evaluates fit_order prefix + random subsets across multiple seeds.
    """
    total_n = len(X_text)
    if n_values is None:
        n_values = [100, 250, 500, 1000, 2000, 4000, 6000, 8000, total_n]
    n_values = sorted({min(n, total_n) for n in n_values})
    if seeds is None:
        seeds = [42, 123, 2026]

    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)
    Xa_c_mod = X_audio - mu_Xa
    Yi_c_mod = Y_image - mu_Yi

    # Precompute modality whitening matrices (alpha=0.1) for fast evaluation
    W_inv_Xa = sym_matrix_power(shrinkage_cov(Xa_c_mod, alpha=0.1), -0.5)
    W_inv_Yi = sym_matrix_power(shrinkage_cov(Yi_c_mod, alpha=0.1), -0.5)
    Xa_w_mod = Xa_c_mod @ W_inv_Xa
    Yi_w_mod = Yi_c_mod @ W_inv_Yi

    rows: list[dict[str, Any]] = []

    def eval_subset(idx: np.ndarray, n_val: int, sampling: str, seed: int) -> None:
        Xs = X_text[idx]
        Ys = Y_text[idx]
        mu_Xs = Xs.mean(axis=0, keepdims=True)
        mu_Ys = Ys.mean(axis=0, keepdims=True)
        Xs_c = Xs - mu_Xs
        Ys_c = Ys - mu_Ys

        # 1. Uncentered
        W_u = fit_orthogonal_procrustes(Xs, Ys)
        rows.append(evaluate_retrieval(
            X_audio @ W_u, Y_image, f"Uncentered (N={n_val})",
            {"variant": "uncentered", "n_anchors": n_val, "sampling": sampling, "seed": seed},
        ))

        # 2. Centered (Anchor mean)
        W_c = fit_orthogonal_procrustes(Xs_c, Ys_c)
        rows.append(evaluate_retrieval(
            (X_audio - mu_Xs) @ W_c + mu_Ys, Y_image, f"Centered Anchor (N={n_val})",
            {"variant": "centered_anchor", "n_anchors": n_val, "sampling": sampling, "seed": seed},
        ))

        # 3. Centered (Modality mean, centered space)
        rows.append(evaluate_retrieval(
            Xa_c_mod @ W_c, Yi_c_mod, f"Centered Modality (N={n_val})",
            {"variant": "centered_modality", "n_anchors": n_val, "sampling": sampling, "seed": seed},
        ))

        # 4. Whitening (Modality stats, alpha=0.1)
        W_inv_Xs = sym_matrix_power(shrinkage_cov(Xs_c, alpha=0.1), -0.5)
        W_inv_Ys = sym_matrix_power(shrinkage_cov(Ys_c, alpha=0.1), -0.5)
        W_w = fit_orthogonal_procrustes(Xs_c @ W_inv_Xs, Ys_c @ W_inv_Ys)
        rows.append(evaluate_retrieval(
            Xa_w_mod @ W_w, Yi_w_mod, f"Whitening Modality a=0.1 (N={n_val})",
            {"variant": "whitening_modality", "n_anchors": n_val, "sampling": sampling, "seed": seed},
        ))

    for n_val in n_values:
        # fit_order prefix
        eval_subset(np.arange(n_val), n_val, "fit_order", 0)
        # Random subsets if n_val < total_n
        if n_val < total_n:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                idx = rng.choice(total_n, size=n_val, replace=False)
                eval_subset(idx, n_val, "random", seed)

    return pd.DataFrame(rows)
