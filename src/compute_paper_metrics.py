from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.procrustes_ablation import fit_orthogonal_procrustes, l2_normalize_rows
from src.run_bidirectional_benchmark import evaluate_bidirectional


def fit_ols(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Solve min_W ||X W - Y||_F via Ordinary Least Squares (float64 -> float32)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    W, _, _, _ = np.linalg.lstsq(X64, Y64, rcond=None)
    return W.astype(np.float32)


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """Solve (X^T X + lam I) W = X^T Y via Ridge Regression (float64 -> float32)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    d = X64.shape[1]
    A = X64.T @ X64 + lam * np.eye(d, dtype=np.float64)
    B = X64.T @ Y64
    W = np.linalg.solve(A, B)
    return W.astype(np.float32)


def matrix_diagnostics(W: np.ndarray) -> dict[str, float]:
    """Compute operator norm, Frobenius norm, singular value extrema, and condition number."""
    W64 = np.asarray(W, dtype=np.float64)
    s = np.linalg.svd(W64, compute_uv=False)
    s_max = float(s[0])
    s_min = float(s[-1])
    cond = float(s_max / s_min) if s_min > 0 else float("inf")
    frob = float(np.linalg.norm(W64, ord="fro"))
    return {
        "w_op_norm": s_max,
        "w_frob_norm": frob,
        "w_s_min": s_min,
        "w_s_max": s_max,
        "w_cond": cond,
    }


def mse_and_sq_l2(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Return (mean per-coordinate MSE, mean per-sample squared L2 error)."""
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    sq = diff ** 2
    return float(np.mean(sq)), float(np.mean(np.sum(sq, axis=1)))


def participation_ratio(X: np.ndarray) -> float:
    """Effective rank (Participation Ratio) of covariance eigenvalues of X."""
    X64 = np.asarray(X, dtype=np.float64)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    ev = s ** 2
    denom = float(np.sum(ev ** 2))
    if denom <= 0:
        return 0.0
    return float((np.sum(ev) ** 2) / denom)


def gram_discrepancy_exact(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Exact Gram discrepancy delta = (1/M) * ||X X^T - Y Y^T||_F
    computed in O(M D^2) via the trace identity:
      ||X X^T - Y Y^T||_F^2 = ||X^T X||_F^2 + ||Y^T Y||_F^2 - 2 ||X^T Y||_F^2.
    """
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    M = X64.shape[0]
    XtX = X64.T @ X64
    YtY = Y64.T @ Y64
    XtY = X64.T @ Y64
    frob_sq = (
        float(np.sum(XtX * XtX))
        + float(np.sum(YtY * YtY))
        - 2.0 * float(np.sum(XtY * XtY))
    )
    frob_sq = max(frob_sq, 0.0)
    return float(np.sqrt(frob_sq) / M)


def compute_ols_vs_procrustes_5000(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Task 1: Full 5,000 Flickr-SoundNet comparison of OLS vs Orthogonal Procrustes,
    full PCA-k sweep, and Ridge Regression interpolation bridge.
    """
    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)

    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt
    Xa_c_anc = X_audio - mu_Xt
    Yi_c_anc = Y_image - mu_Yt
    Xa_c_mod = X_audio - mu_Xa
    Yi_c_mod = Y_image - mu_Yi

    # Fit 512-d maps
    W_ols_unc = fit_ols(X_text, Y_text)
    W_op_unc = fit_orthogonal_procrustes(X_text, Y_text)
    W_ols_cen = fit_ols(Xt_c, Yt_c)
    W_op_cen = fit_orthogonal_procrustes(Xt_c, Yt_c)

    rows_5000: list[dict[str, Any]] = []

    def record_5000(
        solver: str,
        centering: str,
        space: str,
        k: int,
        W: np.ndarray,
        X_fit: np.ndarray,
        Y_fit: np.ndarray,
        audio_mapped: np.ndarray,
        image_target: np.ndarray,
    ) -> None:
        diag = matrix_diagnostics(W)
        tr_mse, tr_sql2 = mse_and_sq_l2(X_fit @ W, Y_fit)
        te_mse, te_sql2 = mse_and_sq_l2(audio_mapped, image_target)
        name = f"{solver} | {centering} ({space})"
        extra = {
            "solver": solver,
            "centering": centering,
            "space": space,
            "k": k,
            **diag,
            "anchor_train_mse": tr_mse,
            "flickr_test_mse": te_mse,
            "anchor_train_sq_l2": tr_sql2,
            "flickr_test_sq_l2": te_sql2,
        }
        rows_5000.append(evaluate_bidirectional(audio_mapped, image_target, name, extra))

    # (a) Uncentered
    for solver, W in [("OLS", W_ols_unc), ("Orthogonal Procrustes", W_op_unc)]:
        record_5000(
            solver, "uncentered", "512d", 512, W,
            X_text, Y_text, X_audio @ W, Y_image,
        )

    # (b1) Anchor-Mean Centered (+ mu_Yt vs Y_image)
    for solver, W in [("OLS", W_ols_cen), ("Orthogonal Procrustes", W_op_cen)]:
        record_5000(
            solver, "anchor_mean_readd", "512d", 512, W,
            Xt_c, Yt_c, Xa_c_anc @ W + mu_Yt, Y_image,
        )

    # (b2) Anchor-Mean Centered (Zero-Mean Space: vs Y_image - mu_Yt)
    for solver, W in [("OLS", W_ols_cen), ("Orthogonal Procrustes", W_op_cen)]:
        record_5000(
            solver, "anchor_mean_zero", "512d", 512, W,
            Xt_c, Yt_c, Xa_c_anc @ W, Yi_c_anc,
        )

    # (c) Modality-Mean Centered (Zero-Mean Space)
    for solver, W in [("OLS", W_ols_cen), ("Orthogonal Procrustes", W_op_cen)]:
        record_5000(
            solver, "modality_mean_zero", "512d", 512, W,
            Xt_c, Yt_c, Xa_c_mod @ W, Yi_c_mod,
        )

    # (d) Modality-Mean Centered (+ Re-added Image Mean)
    for solver, W in [("OLS", W_ols_cen), ("Orthogonal Procrustes", W_op_cen)]:
        record_5000(
            solver, "modality_mean_readd", "512d", 512, W,
            Xt_c, Yt_c, Xa_c_mod @ W + mu_Yi, Y_image,
        )

    # (e) PCA-k Subspace sweep (Modality-Mean Centered in k-space)
    _, Sx, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, Sy, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_full = Vxt.T.astype(np.float32)
    Vy_full = Vyt.T.astype(np.float32)
    var_x = (Sx ** 2) / np.sum(Sx ** 2)
    var_y = (Sy ** 2) / np.sum(Sy ** 2)

    k_values = [16, 32, 64, 96, 128, 192, 256, 384, 512]
    rows_pca: list[dict[str, Any]] = []

    for k in k_values:
        Vx = Vx_full[:, :k]
        Vy = Vy_full[:, :k]
        ev_x = float(np.sum(var_x[:k]))
        ev_y = float(np.sum(var_y[:k]))

        Xk = Xt_c @ Vx
        Yk = Yt_c @ Vy
        Xak = Xa_c_mod @ Vx
        Yik = Yi_c_mod @ Vy

        W_ols_k = fit_ols(Xk, Yk)
        W_op_k = fit_orthogonal_procrustes(Xk, Yk)

        for solver, Wk in [("OLS", W_ols_k), ("Orthogonal Procrustes", W_op_k)]:
            diag = matrix_diagnostics(Wk)
            tr_mse, tr_sql2 = mse_and_sq_l2(Xk @ Wk, Yk)
            te_mse, te_sql2 = mse_and_sq_l2(Xak @ Wk, Yik)
            extra = {
                "solver": solver,
                "centering": "modality_mean_kspace",
                "space": f"pca_{k}",
                "k": k,
                "ev_x": ev_x,
                "ev_y": ev_y,
                **diag,
                "anchor_train_mse": tr_mse,
                "flickr_test_mse": te_mse,
                "anchor_train_sq_l2": tr_sql2,
                "flickr_test_sq_l2": te_sql2,
            }
            row = evaluate_bidirectional(
                Xak @ Wk, Yik, f"{solver} | PCA-{k} (Modality Mean, k-space)", extra
            )
            rows_pca.append(row)
            if k in (128, 192):
                # Also include key PCA-128 / PCA-192 rows in main 5000 table
                row_main = {key: val for key, val in row.items() if key not in ("ev_x", "ev_y")}
                rows_5000.append(row_main)

    # Supplementary Ridge Regression bridge under Modality-Mean Zero-Mean Space (512-d)
    rows_ridge: list[dict[str, Any]] = []
    # Start with lambda = 0 (OLS)
    for label, lam, W in [
        ("OLS (lam=0)", 0.0, W_ols_cen),
        ("Ridge (lam=0.1)", 0.1, fit_ridge(Xt_c, Yt_c, 0.1)),
        ("Ridge (lam=1.0)", 1.0, fit_ridge(Xt_c, Yt_c, 1.0)),
        ("Ridge (lam=10.0)", 10.0, fit_ridge(Xt_c, Yt_c, 10.0)),
        ("Ridge (lam=100.0)", 100.0, fit_ridge(Xt_c, Yt_c, 100.0)),
        ("Orthogonal Procrustes", np.nan, W_op_cen),
    ]:
        diag = matrix_diagnostics(W)
        tr_mse, tr_sql2 = mse_and_sq_l2(Xt_c @ W, Yt_c)
        te_mse, te_sql2 = mse_and_sq_l2(Xa_c_mod @ W, Yi_c_mod)
        extra = {
            "solver": label,
            "lambda": lam,
            "centering": "modality_mean_zero",
            **diag,
            "anchor_train_mse": tr_mse,
            "flickr_test_mse": te_mse,
            "anchor_train_sq_l2": tr_sql2,
            "flickr_test_sq_l2": te_sql2,
        }
        rows_ridge.append(evaluate_bidirectional(Xa_c_mod @ W, Yi_c_mod, label, extra))

    return pd.DataFrame(rows_5000), pd.DataFrame(rows_pca), pd.DataFrame(rows_ridge)


def compute_calsplit_ols_vs_procrustes(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    cal_size: int = 1000,
    seeds: list[int] | None = None,
    pca_ks: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Task 2: Inductive Calibration Split (1,000 Cal / 4,000 Test, 5 seeds)
    comparing OLS vs Orthogonal Procrustes on 512-d Modality-Mean (Zero)
    and PCA-128 / PCA-192 Modality-Mean (k-space).
    """
    if seeds is None:
        seeds = [42, 123, 2026, 7, 99]
    if pca_ks is None:
        pca_ks = [128, 192]

    n_total = len(X_audio)
    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt

    W_ols_512 = fit_ols(Xt_c, Yt_c)
    W_op_512 = fit_orthogonal_procrustes(Xt_c, Yt_c)

    _, _, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_full = Vxt.T.astype(np.float32)
    Vy_full = Vyt.T.astype(np.float32)

    pca_maps: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in pca_ks:
        Vx = Vx_full[:, :k]
        Vy = Vy_full[:, :k]
        Xk = Xt_c @ Vx
        Yk = Yt_c @ Vy
        pca_maps[k] = (Vx, Vy, fit_ols(Xk, Yk), fit_orthogonal_procrustes(Xk, Yk))

    raw_rows: list[dict[str, Any]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        cal_idx = perm[:cal_size]
        test_idx = perm[cal_size:]
        n_test = len(test_idx)

        Xa_cal, Yi_cal = X_audio[cal_idx], Y_image[cal_idx]
        Xa_test, Yi_test = X_audio[test_idx], Y_image[test_idx]

        regimes = [
            (
                "inductive_cal1000_test4000",
                cal_size,
                Xa_cal.mean(axis=0, keepdims=True),
                Yi_cal.mean(axis=0, keepdims=True),
            ),
            (
                "transductive_oracle_test4000",
                n_test,
                Xa_test.mean(axis=0, keepdims=True),
                Yi_test.mean(axis=0, keepdims=True),
            ),
        ]

        for regime, n_cal_used, mu_Xa, mu_Yi in regimes:
            Xa_c = Xa_test - mu_Xa
            Yi_c = Yi_test - mu_Yi

            # 512-d Modality-Mean (Zero)
            for solver, W in [("OLS", W_ols_512), ("Orthogonal Procrustes", W_op_512)]:
                raw_rows.append(
                    evaluate_bidirectional(
                        Xa_c @ W,
                        Yi_c,
                        f"{solver} | 512d_modality_zero | {regime}",
                        {
                            "solver": solver,
                            "arch": "512d_modality_zero",
                            "k": 512,
                            "regime": regime,
                            "seed": seed,
                            "n_cal": n_cal_used,
                            "n_test": n_test,
                        },
                    )
                )

            # PCA-128 & PCA-192 Modality-Mean (k-space)
            for k in pca_ks:
                Vx, Vy, W_ols_k, W_op_k = pca_maps[k]
                Xak = Xa_c @ Vx
                Yik = Yi_c @ Vy
                for solver, Wk in [("OLS", W_ols_k), ("Orthogonal Procrustes", W_op_k)]:
                    raw_rows.append(
                        evaluate_bidirectional(
                            Xak @ Wk,
                            Yik,
                            f"{solver} | pca{k}_modality_kspace | {regime}",
                            {
                                "solver": solver,
                                "arch": f"pca{k}_modality_kspace",
                                "k": k,
                                "regime": regime,
                                "seed": seed,
                                "n_cal": n_cal_used,
                                "n_test": n_test,
                            },
                        )
                    )

    df_raw = pd.DataFrame(raw_rows)
    metrics = ["a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map", "mean_cosine"]
    df_sum = (
        df_raw.groupby(["solver", "arch", "k", "regime", "n_cal", "n_test"], as_index=False)[metrics]
        .agg(["mean", "std"])
    )
    df_sum.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in df_sum.columns.to_flat_index()
    ]
    return df_sum, df_raw


def compute_procrustes_bounds(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Task 3: Maystre, Gonzalez, Park (2025) Procrustes Bounds & Gram Discrepancy
    (arXiv:2510.13406):
      delta = (1/M) * ||X X^T - Y Y^T||_F
      E_emp(Q) = (1/M) * ||X Q - Y||_F^2
      Theorem 1 / Corollary 1 upper bound: E_emp(Q*) <= sqrt(2 * D) * delta
    """
    # Sanity check: trace identity matches explicit Gram difference on M=256 subset
    X_chk = X_audio[:256].astype(np.float64)
    Y_chk = Y_image[:256].astype(np.float64)
    delta_explicit = float(np.linalg.norm(X_chk @ X_chk.T - Y_chk @ Y_chk.T, ord="fro") / 256)
    delta_trace = gram_discrepancy_exact(X_chk, Y_chk)
    assert abs(delta_explicit - delta_trace) < 1e-12, (
        f"Trace identity mismatch: {delta_explicit} vs {delta_trace}"
    )

    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)

    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt
    Xa_c_anc = X_audio - mu_Xt
    Yi_c_anc = Y_image - mu_Yt
    Xa_c_mod = X_audio - mu_Xa
    Yi_c_mod = Y_image - mu_Yi

    # PCA-128 bases from centered text anchors
    _, _, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx128 = Vxt[:128].T.astype(np.float32)
    Vy128 = Vyt[:128].T.astype(np.float32)

    # Text-fitted orthogonal maps transferred to Flickr
    W_op_raw = fit_orthogonal_procrustes(X_text, Y_text)
    W_op_cen = fit_orthogonal_procrustes(Xt_c, Yt_c)
    W_op_cen_l2 = fit_orthogonal_procrustes(l2_normalize_rows(Xt_c), l2_normalize_rows(Yt_c))
    W_op_pca128 = fit_orthogonal_procrustes(Xt_c @ Vx128, Yt_c @ Vy128)
    W_op_pca128_l2 = fit_orthogonal_procrustes(
        l2_normalize_rows(Xt_c @ Vx128), l2_normalize_rows(Yt_c @ Vy128)
    )

    settings: list[dict[str, Any]] = [
        # 1) Anchor Text Bridge (full M=10,192)
        {
            "domain": "anchor_text_bridge",
            "setting": "Anchor Text: Raw L2 (512-d)",
            "X": l2_normalize_rows(X_text),
            "Y": l2_normalize_rows(Y_text),
            "W_transferred": W_op_raw,
            "W_transferred_l2": W_op_raw,
        },
        {
            "domain": "anchor_text_bridge",
            "setting": "Anchor Text: Centered + L2-renorm (512-d)",
            "X": l2_normalize_rows(Xt_c),
            "Y": l2_normalize_rows(Yt_c),
            "W_transferred": W_op_cen,
            "W_transferred_l2": W_op_cen_l2,
        },
        {
            "domain": "anchor_text_bridge",
            "setting": "Anchor Text: PCA-128 + L2-renorm (128-d)",
            "X": l2_normalize_rows(Xt_c @ Vx128),
            "Y": l2_normalize_rows(Yt_c @ Vy128),
            "W_transferred": W_op_pca128,
            "W_transferred_l2": W_op_pca128_l2,
        },
        # 2) Flickr Audio-Image Pairs (M=5,000)
        {
            "domain": "flickr_audio_image",
            "setting": "Flickr Audio-Image: Raw L2 (512-d)",
            "X": l2_normalize_rows(X_audio),
            "Y": l2_normalize_rows(Y_image),
            "W_transferred": W_op_raw,
            "W_transferred_l2": W_op_raw,
        },
        {
            "domain": "flickr_audio_image",
            "setting": "Flickr Audio-Image: Anchor-Centered + L2-renorm (512-d)",
            "X": l2_normalize_rows(Xa_c_anc),
            "Y": l2_normalize_rows(Yi_c_anc),
            "W_transferred": W_op_cen,
            "W_transferred_l2": W_op_cen_l2,
        },
        {
            "domain": "flickr_audio_image",
            "setting": "Flickr Audio-Image: Modality-Centered + L2-renorm (512-d)",
            "X": l2_normalize_rows(Xa_c_mod),
            "Y": l2_normalize_rows(Yi_c_mod),
            "W_transferred": W_op_cen,
            "W_transferred_l2": W_op_cen_l2,
        },
        {
            "domain": "flickr_audio_image",
            "setting": "Flickr Audio-Image: PCA-128 Modality-Centered + L2-renorm (128-d)",
            "X": l2_normalize_rows(Xa_c_mod @ Vx128),
            "Y": l2_normalize_rows(Yi_c_mod @ Vy128),
            "W_transferred": W_op_pca128,
            "W_transferred_l2": W_op_pca128_l2,
        },
    ]

    records: list[dict[str, Any]] = []
    for cfg in settings:
        X = cfg["X"].astype(np.float64)
        Y = cfg["Y"].astype(np.float64)
        M, D = X.shape

        delta = gram_discrepancy_exact(X, Y)
        Q_oracle = fit_orthogonal_procrustes(X, Y).astype(np.float64)
        W_tr = cfg["W_transferred"].astype(np.float64)
        W_tr_l2 = cfg["W_transferred_l2"].astype(np.float64)

        emp_oracle = float(np.sum((X @ Q_oracle - Y) ** 2) / M)
        emp_transferred = float(np.sum((X @ W_tr - Y) ** 2) / M)
        emp_transferred_l2 = float(np.sum((X @ W_tr_l2 - Y) ** 2) / M)

        cos_oracle = float(np.mean(np.sum((X @ Q_oracle) * Y, axis=1)))
        cos_transferred = float(np.mean(np.sum((X @ W_tr) * Y, axis=1)))

        bound_D = float(np.sqrt(2.0 * D) * delta)
        pr_x = participation_ratio(X)
        pr_y = participation_ratio(Y)
        r_eff_max = max(pr_x, pr_y)
        bound_r_eff = float(np.sqrt(2.0 * r_eff_max) * delta)

        # Verify Maystre et al. (2025) Theorem 1 / Corollary 1 inequality
        bound_holds = bool(emp_oracle <= bound_D + 1e-9)
        assert bound_holds, f"Bound violated for {cfg['setting']}: {emp_oracle} > {bound_D}"

        records.append(
            {
                "domain": cfg["domain"],
                "setting": cfg["setting"],
                "M": int(M),
                "D": int(D),
                "gram_discrepancy_delta": delta,
                "emp_error_oracle": emp_oracle,
                "emp_error_transferred_W_op": emp_transferred,
                "emp_error_transferred_W_op_l2fit": emp_transferred_l2,
                "mean_cos_oracle": cos_oracle,
                "mean_cos_transferred_W_op": cos_transferred,
                "transfer_gap": emp_transferred - emp_oracle,
                "bound_sqrt_2D_delta": bound_D,
                "bound_tightness_ratio": bound_D / emp_oracle if emp_oracle > 0 else float("inf"),
                "pr_x": pr_x,
                "pr_y": pr_y,
                "r_eff_max": r_eff_max,
                "bound_sqrt_2reff_delta": bound_r_eff,
                "theorem1_bound_holds": bound_holds,
            }
        )

    df_bounds = pd.DataFrame(records)
    payload = {
        "reference": "Maystre, Gonzalez, Park (2025), When Embedding Models Meet: Procrustes Bounds and Applications (arXiv:2510.13406)",
        "formulas": {
            "gram_discrepancy_delta": "(1/M) * ||X X^T - Y Y^T||_F (computed exactly via trace identity in float64)",
            "emp_error": "(1/M) * ||X Q - Y||_F^2 = E_i[||Q^T x_i - y_i||_2^2]",
            "theoretical_bound_D": "sqrt(2 * D) * delta",
            "effective_rank_bound": "sqrt(2 * max(PR_X, PR_Y)) * delta",
        },
        "trace_identity_check_max_abs_err": abs(delta_explicit - delta_trace),
        "results": records,
    }
    return df_bounds, payload


def build_external_dl_baselines() -> pd.DataFrame:
    """Task 4: Exact Flickr-SoundNet external deep learning baseline numbers (in %).
    """
    rows = [
        {
            "model": "Wav2CLIP",
            "a2i_r1_pct": 1.44,
            "a2i_r5_pct": 5.06,
            "a2i_map_pct": 1.41,
            "i2a_r1_pct": 2.36,
            "i2a_r5_pct": 8.32,
            "i2a_map_pct": 3.50,
            "units": "percent",
            "benchmark": "Flickr-SoundNet",
            "supervision": "Audio-Image distilled from CLIP (VGGSound)",
        },
        {
            "model": "AudioCLIP",
            "a2i_r1_pct": 1.12,
            "a2i_r5_pct": 3.48,
            "a2i_map_pct": 1.59,
            "i2a_r1_pct": 1.70,
            "i2a_r5_pct": 5.58,
            "i2a_map_pct": 2.45,
            "units": "percent",
            "benchmark": "Flickr-SoundNet",
            "supervision": "Tri-modal contrastive (AudioSet)",
        },
        {
            "model": "Img2Wav (Base)",
            "a2i_r1_pct": 2.62,
            "a2i_r5_pct": 8.72,
            "a2i_map_pct": 1.63,
            "i2a_r1_pct": 4.46,
            "i2a_r5_pct": 14.12,
            "i2a_map_pct": 3.21,
            "units": "percent",
            "benchmark": "Flickr-SoundNet",
            "supervision": "Paired Audio-Image contrastive",
        },
        {
            "model": "C-MCR",
            "a2i_r1_pct": 1.38,
            "a2i_r5_pct": 5.92,
            "a2i_map_pct": 1.40,
            "i2a_r1_pct": 2.32,
            "i2a_r5_pct": 9.54,
            "i2a_map_pct": 3.30,
            "units": "percent",
            "benchmark": "Flickr-SoundNet",
            "supervision": "Text-bridged contrastive (neural projector)",
        },
        {
            "model": "Bind & Conquer",
            "a2i_r1_pct": 9.50,
            "a2i_r5_pct": 25.92,
            "a2i_map_pct": 7.89,
            "i2a_r1_pct": 10.16,
            "i2a_r5_pct": 27.76,
            "i2a_map_pct": 10.05,
            "units": "percent",
            "benchmark": "Flickr-SoundNet",
            "supervision": "Paired / advanced cross-modal binding",
        },
    ]
    return pd.DataFrame(rows)


def verify_no_nans(df: pd.DataFrame, name: str, allow_nan_cols: set[str] | None = None) -> None:
    allow = allow_nan_cols or set()
    check_cols = [c for c in df.columns if c not in allow]
    nans = int(df[check_cols].isna().sum().sum())
    if nans > 0:
        raise ValueError(f"Found {nans} NaN(s) in {name} (cols={check_cols})")
    num_df = df[check_cols].select_dtypes(include=[np.number])
    infs = int(np.isinf(num_df.to_numpy()).sum())
    if infs > 0:
        raise ValueError(f"Found {infs} Inf(s) in {name}")


def main() -> None:
    t0 = time.time()
    cache_dir = Path("outputs/embeddings")
    out_dir = Path("outputs/paper_metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    a = np.load(cache_dir / "anchor_embeddings.npz")
    f = np.load(cache_dir / "flickr_embeddings.npz")
    X_text, Y_text = a["X_text"], a["Y_text"]
    X_audio, Y_image = f["X_audio"], f["Y_image"]
    print(f"Loaded embeddings: anchors={X_text.shape}, flickr={X_audio.shape}")

    # 1. OLS vs Orthogonal Procrustes (Full 5,000 + PCA-k + Ridge bridge)
    df_5000, df_pca, df_ridge = compute_ols_vs_procrustes_5000(
        X_text, Y_text, X_audio, Y_image
    )
    verify_no_nans(df_5000, "ols_vs_procrustes_5000")
    verify_no_nans(df_pca, "ols_vs_procrustes_pca_k")
    verify_no_nans(df_ridge, "ridge_bridge_5000", allow_nan_cols={"lambda"})

    df_5000.to_csv(out_dir / "ols_vs_procrustes_5000.csv", index=False)
    df_pca.to_csv(out_dir / "ols_vs_procrustes_pca_k.csv", index=False)
    df_ridge.to_csv(out_dir / "ridge_bridge_5000.csv", index=False)
    print(f"[1/4] OLS vs Procrustes + PCA-k + Ridge done ({time.time() - t0:.1f}s)")

    # 2. Inductive Calibration Split (1,000 Cal / 4,000 Test, 5 seeds)
    df_cal_sum, df_cal_raw = compute_calsplit_ols_vs_procrustes(
        X_text, Y_text, X_audio, Y_image
    )
    verify_no_nans(df_cal_sum, "ols_vs_procrustes_calsplit")
    verify_no_nans(df_cal_raw, "ols_vs_procrustes_calsplit_per_seed")
    df_cal_sum.to_csv(out_dir / "ols_vs_procrustes_calsplit.csv", index=False)
    df_cal_raw.to_csv(out_dir / "ols_vs_procrustes_calsplit_per_seed.csv", index=False)
    print(f"[2/4] Calibration split OLS vs Procrustes done ({time.time() - t0:.1f}s)")

    # 3. Maystre et al. (2025) Procrustes Bounds & Gram Discrepancy
    df_bounds, bounds_json = compute_procrustes_bounds(
        X_text, Y_text, X_audio, Y_image
    )
    verify_no_nans(df_bounds, "procrustes_bounds")
    df_bounds.to_csv(out_dir / "procrustes_bounds.csv", index=False)
    with open(out_dir / "procrustes_bounds.json", "w", encoding="utf-8") as fh:
        json.dump(bounds_json, fh, indent=2)
    print(f"[3/4] Procrustes bounds & Gram discrepancy done ({time.time() - t0:.1f}s)")

    # 4. External Deep Learning Baselines Table
    df_ext = build_external_dl_baselines()
    verify_no_nans(df_ext, "external_dl_baselines_soundnet")
    df_ext.to_csv(out_dir / "external_dl_baselines_soundnet.csv", index=False)
    print(f"[4/4] External DL baselines saved ({time.time() - t0:.1f}s)")

    # Print concise summaries
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)

    print("\n=== 1A. OLS vs ORTHOGONAL PROCRUSTES (FULL 5,000) ===")
    cols_1 = [
        "solver", "centering", "space", "w_op_norm", "w_cond",
        "anchor_train_mse", "flickr_test_mse",
        "a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map",
    ]
    print(df_5000[cols_1].to_string(index=False))

    print("\n=== 1B. RIDGE REGRESSION BRIDGE (512-d MODALITY-MEAN ZERO) ===")
    cols_r = [
        "solver", "w_op_norm", "w_frob_norm", "w_cond",
        "anchor_train_mse", "flickr_test_mse",
        "a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map",
    ]
    print(df_ridge[cols_r].to_string(index=False))

    print("\n=== 1C. PCA-K SWEEP (OLS vs PROCRUSTES, MODALITY-MEAN K-SPACE) ===")
    cols_p = [
        "solver", "k", "w_op_norm", "w_cond",
        "a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map",
    ]
    print(df_pca[cols_p].to_string(index=False))

    print("\n=== 2. CALIBRATION SPLIT (1,000 CAL / 4,000 TEST, 5 SEEDS) ===")
    cols_c = [
        "solver", "arch", "regime",
        "a2i_r1_mean", "a2i_r5_mean", "a2i_map_mean",
        "i2a_r1_mean", "i2a_r5_mean", "i2a_map_mean",
    ]
    print(df_cal_sum[cols_c].to_string(index=False))

    print("\n=== 3. MAYSTRE ET AL. (2025) PROCRUSTES BOUNDS & GRAM DISCREPANCY ===")
    cols_b = [
        "setting", "M", "D", "gram_discrepancy_delta",
        "emp_error_oracle", "emp_error_transferred_W_op",
        "bound_sqrt_2D_delta", "bound_sqrt_2reff_delta", "theorem1_bound_holds",
    ]
    print(df_bounds[cols_b].to_string(index=False))

    print(f"\nAll outputs verified with zero NaNs/Infs in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
