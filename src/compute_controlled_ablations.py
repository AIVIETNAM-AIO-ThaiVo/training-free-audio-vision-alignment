from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.procrustes_ablation import fit_orthogonal_procrustes
from src.run_bidirectional_benchmark import evaluate_bidirectional

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "outputs" / "embeddings"
OUT_DIR = ROOT / "outputs" / "paper_metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fit_ols(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    W, _, _, _ = np.linalg.lstsq(X.astype(np.float64), Y.astype(np.float64), rcond=None)
    return W.astype(np.float32)


def solve_map(X: np.ndarray, Y: np.ndarray, solver: str) -> np.ndarray:
    if solver == "OLS":
        return fit_ols(X, Y)
    if solver == "OP":
        return fit_orthogonal_procrustes(X, Y)
    raise ValueError(solver)


def compute_controlled_centering(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
) -> pd.DataFrame:
    """
    Controlled Centering Ablation for BOTH OLS and OP:
      - Fix N = 10,192 anchors.
      - Evaluate at fixed k = 128 (non-degenerate for both OLS & OP) and fixed k = 512.
      - Centering regimes: uncentered, anchor_mean, modality_mean_readd, modality_mean_zero.
    """
    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)

    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt
    Xa_c = X_audio - mu_Xa
    Yi_c = Y_image - mu_Yi

    # Top-128 SVD bases on centered anchors (and uncentered anchors for uncentered PCA-128)
    _, _, Vxt_c = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt_c = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx128_c = Vxt_c[:128].T.astype(np.float32)
    Vy128_c = Vyt_c[:128].T.astype(np.float32)

    _, _, Vxt_u = np.linalg.svd(X_text.astype(np.float64), full_matrices=False)
    _, _, Vyt_u = np.linalg.svd(Y_text.astype(np.float64), full_matrices=False)
    Vx128_u = Vxt_u[:128].T.astype(np.float32)
    Vy128_u = Vyt_u[:128].T.astype(np.float32)

    rows: list[dict[str, Any]] = []

    for solver in ("OLS", "OP"):
        # --- Fixed k = 512 ---
        W_u512 = solve_map(X_text, Y_text, solver)
        W_c512 = solve_map(Xt_c, Yt_c, solver)
        rows.append(evaluate_bidirectional(
            X_audio @ W_u512, Y_image, f"{solver} | 512d | uncentered",
            {"solver": solver, "k": 512, "centering": "uncentered"},
        ))
        rows.append(evaluate_bidirectional(
            (X_audio - mu_Xt) @ W_c512 + mu_Yt, Y_image, f"{solver} | 512d | anchor_mean",
            {"solver": solver, "k": 512, "centering": "anchor_mean"},
        ))
        rows.append(evaluate_bidirectional(
            Xa_c @ W_c512 + mu_Yi, Y_image, f"{solver} | 512d | modality_readd",
            {"solver": solver, "k": 512, "centering": "modality_readd"},
        ))
        rows.append(evaluate_bidirectional(
            Xa_c @ W_c512, Yi_c, f"{solver} | 512d | modality_zero",
            {"solver": solver, "k": 512, "centering": "modality_zero"},
        ))

        # --- Fixed k = 128 (subspace where OLS does not collapse) ---
        W_u128 = solve_map(X_text @ Vx128_u, Y_text @ Vy128_u, solver)
        W_c128 = solve_map(Xt_c @ Vx128_c, Yt_c @ Vy128_c, solver)

        rows.append(evaluate_bidirectional(
            (X_audio @ Vx128_u) @ W_u128, Y_image @ Vy128_u, f"{solver} | PCA-128 | uncentered",
            {"solver": solver, "k": 128, "centering": "uncentered"},
        ))
        rows.append(evaluate_bidirectional(
            ((X_audio - mu_Xt) @ Vx128_c @ W_c128) @ Vy128_c.T + mu_Yt, Y_image,
            f"{solver} | PCA-128 | anchor_mean",
            {"solver": solver, "k": 128, "centering": "anchor_mean"},
        ))
        rows.append(evaluate_bidirectional(
            (Xa_c @ Vx128_c @ W_c128) @ Vy128_c.T + mu_Yi, Y_image,
            f"{solver} | PCA-128 | modality_readd",
            {"solver": solver, "k": 128, "centering": "modality_readd"},
        ))
        rows.append(evaluate_bidirectional(
            Xa_c @ Vx128_c @ W_c128, Yi_c @ Vy128_c,
            f"{solver} | PCA-128 | modality_zero",
            {"solver": solver, "k": 128, "centering": "modality_zero"},
        ))

    return pd.DataFrame(rows)


def compute_controlled_anchor_n(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
) -> pd.DataFrame:
    """
    Controlled Anchor Sample Size N Ablation for BOTH OLS and OP:
      - Fix Modality-Mean Zero centering and PCA-128 subspace (k_eff = min(128, N-1)).
      - Sweep N in [250, 500, 1000, 2000, 4000, 6000, 8000, 10192] using fit_order prefix
        plus 3 random seeds [42, 123, 2026] for mean/std stability.
    """
    total_n = len(X_text)
    n_values = [250, 500, 1000, 2000, 4000, 6000, 8000, total_n]
    seeds = [42, 123, 2026]

    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)
    Xa_c = X_audio - mu_Xa
    Yi_c = Y_image - mu_Yi

    rows: list[dict[str, Any]] = []

    def eval_idx(idx: np.ndarray, n_val: int, sampling: str, seed: int) -> None:
        Xs = X_text[idx]
        Ys = Y_text[idx]
        Xs_c = Xs - Xs.mean(axis=0, keepdims=True)
        Ys_c = Ys - Ys.mean(axis=0, keepdims=True)

        _, _, Vxt = np.linalg.svd(Xs_c.astype(np.float64), full_matrices=False)
        _, _, Vyt = np.linalg.svd(Ys_c.astype(np.float64), full_matrices=False)
        Vx = Vxt[:128].T.astype(np.float32)
        Vy = Vyt[:128].T.astype(np.float32)

        Xk = Xs_c @ Vx
        Yk = Ys_c @ Vy
        Xak = Xa_c @ Vx
        Yik = Yi_c @ Vy

        for solver in ("OLS", "OP"):
            W = solve_map(Xk, Yk, solver)
            rows.append(evaluate_bidirectional(
                Xak @ W, Yik, f"{solver} | PCA-128 | N={n_val}",
                {"solver": solver, "k": 128, "n_anchors": n_val, "sampling": sampling, "seed": seed},
            ))

    for n_val in n_values:
        eval_idx(np.arange(n_val), n_val, "fit_order", 0)
        if n_val < total_n:
            for sd in seeds:
                rng = np.random.default_rng(sd)
                idx = rng.choice(total_n, size=n_val, replace=False)
                eval_idx(idx, n_val, "random", sd)

    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    a = np.load(EMB_DIR / "anchor_embeddings.npz")
    f = np.load(EMB_DIR / "flickr_embeddings.npz")
    X_text, Y_text = a["X_text"], a["Y_text"]
    X_audio, Y_image = f["X_audio"], f["Y_image"]

    df_cent = compute_controlled_centering(X_text, Y_text, X_audio, Y_image)
    df_cent.to_csv(OUT_DIR / "controlled_centering_ols_vs_op.csv", index=False)
    print("=== CONTROLLED CENTERING (OLS vs OP) ===")
    print(df_cent[["solver", "k", "centering", "a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]].to_string(index=False))

    df_anc = compute_controlled_anchor_n(X_text, Y_text, X_audio, Y_image)
    df_anc.to_csv(OUT_DIR / "controlled_anchor_n_ols_vs_op.csv", index=False)
    print("\n=== CONTROLLED ANCHOR N (OLS vs OP, fit_order, PCA-128) ===")
    sub = df_anc[df_anc["sampling"] == "fit_order"]
    print(sub[["solver", "n_anchors", "a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]].to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
