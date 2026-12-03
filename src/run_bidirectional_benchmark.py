from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.procrustes_ablation import (
    fit_orthogonal_procrustes,
    l2_normalize_rows,
    shrinkage_cov,
    sym_matrix_power,
)


def evaluate_bidirectional(
    audio_mapped: np.ndarray,
    image_target: np.ndarray,
    name: str,
    extra: dict[str, Any] | None = None,
    batch_size: int = 512,
) -> dict[str, Any]:
    """
    Evaluate both Audio -> Image (A2I) and Image -> Audio (I2A) retrieval.
    Metrics: Recall@1, Recall@5, and mAP.
    Note: For 1-to-1 matched pairs (1 relevant item per query), AP_i = 1 / rank_i,
    so mAP = mean(1 / rank_i).
    """
    A = l2_normalize_rows(audio_mapped)
    I = l2_normalize_rows(image_target)
    n = len(A)

    diag_cos = np.sum(A * I, axis=1)
    ranks_a2i = np.empty(n, dtype=np.int32)
    ranks_i2a = np.empty(n, dtype=np.int32)

    I_t = I.T
    A_t = A.T
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        row_idx = np.arange(end - start)
        col_idx = np.arange(start, end)

        sims_a2i = A[start:end] @ I_t
        pos_a2i = sims_a2i[row_idx, col_idx][:, None]
        ranks_a2i[start:end] = np.sum(sims_a2i > pos_a2i, axis=1) + 1

        sims_i2a = I[start:end] @ A_t
        pos_i2a = sims_i2a[row_idx, col_idx][:, None]
        ranks_i2a[start:end] = np.sum(sims_i2a > pos_i2a, axis=1) + 1

    res: dict[str, Any] = {
        "method": name,
        "a2i_r1": float(np.mean(ranks_a2i <= 1)),
        "a2i_r5": float(np.mean(ranks_a2i <= 5)),
        "a2i_map": float(np.mean(1.0 / ranks_a2i)),
        "i2a_r1": float(np.mean(ranks_i2a <= 1)),
        "i2a_r5": float(np.mean(ranks_i2a <= 5)),
        "i2a_map": float(np.mean(1.0 / ranks_i2a)),
        "mean_cosine": float(np.mean(diag_cos)),
    }
    if extra:
        res.update(extra)
    return res


def run_moment_ablations_bidir(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)

    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt
    Xa_c_mod = X_audio - mu_Xa
    Yi_c_mod = Y_image - mu_Yi

    # 1. Uncentered
    W_unc = fit_orthogonal_procrustes(X_text, Y_text)
    rows.append(evaluate_bidirectional(
        X_audio @ W_unc, Y_image, "Procrustes (Uncentered)",
        {"family": "1_centering", "centering": "none", "alpha": np.nan},
    ))

    # 2. Centered: Anchor Mean
    W_cen = fit_orthogonal_procrustes(Xt_c, Yt_c)
    rows.append(evaluate_bidirectional(
        (X_audio - mu_Xt) @ W_cen + mu_Yt, Y_image, "Procrustes (Centered: Anchor Mean)",
        {"family": "1_centering", "centering": "anchor_mean", "alpha": np.nan},
    ))

    # 3. Centered: Modality Mean (Centered Space)
    rows.append(evaluate_bidirectional(
        Xa_c_mod @ W_cen, Yi_c_mod, "Procrustes (Centered: Modality Mean, Centered Space)",
        {"family": "1_centering", "centering": "modality_mean_zero", "alpha": np.nan},
    ))
    rows.append(evaluate_bidirectional(
        Xa_c_mod @ W_cen + mu_Yi, Y_image, "Procrustes (Centered: Modality Mean + Image Mean)",
        {"family": "1_centering", "centering": "modality_mean_readd", "alpha": np.nan},
    ))

    # 4. Whitening & CORAL across alpha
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

        W_white = fit_orthogonal_procrustes(Xt_c @ W_inv_Xt, Yt_c @ W_inv_Yt)

        pred_w_anc = (X_audio - mu_Xt) @ W_inv_Xt @ W_white
        tgt_w_anc = (Y_image - mu_Yt) @ W_inv_Yt
        rows.append(evaluate_bidirectional(
            pred_w_anc, tgt_w_anc, f"Whitening+Procrustes (Anchor stats, a={alpha})",
            {"family": "2_whitening_anchor", "centering": "anchor_mean", "alpha": alpha},
        ))

        pred_coral_anc = pred_w_anc @ W_pos_Yt + mu_Yt
        rows.append(evaluate_bidirectional(
            pred_coral_anc, Y_image, f"CORAL+Procrustes (Anchor stats, a={alpha})",
            {"family": "3_coral_anchor", "centering": "anchor_mean", "alpha": alpha},
        ))

        pred_w_mod = Xa_c_mod @ W_inv_Xa @ W_white
        tgt_w_mod = Yi_c_mod @ W_inv_Yi
        rows.append(evaluate_bidirectional(
            pred_w_mod, tgt_w_mod, f"Whitening+Procrustes (Modality stats, a={alpha})",
            {"family": "4_whitening_modality", "centering": "modality_mean", "alpha": alpha},
        ))

        pred_coral_mod = pred_w_mod @ W_pos_Yi + mu_Yi
        rows.append(evaluate_bidirectional(
            pred_coral_mod, Y_image, f"CORAL+Procrustes (Modality stats, a={alpha})",
            {"family": "5_coral_modality", "centering": "modality_mean", "alpha": alpha},
        ))

    return pd.DataFrame(rows)


def run_pca_k_ablations_bidir(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    k_values: list[int] | None = None,
) -> pd.DataFrame:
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

        rows.append(evaluate_bidirectional(
            (Xa_c_anc @ Vx @ Wk) @ Vy.T + mu_Yt, Y_image,
            f"PCA-{k} Procrustes (Anchor Mean)",
            {"variant": "pca_anchor_mean", "k": k, "ev_x": ev_x, "ev_y": ev_y},
        ))
        rows.append(evaluate_bidirectional(
            Xa_c_mod @ Vx @ Wk, Yi_c_mod @ Vy,
            f"PCA-{k} Procrustes (Modality Mean, k-space)",
            {"variant": "pca_modality_mean_kspace", "k": k, "ev_x": ev_x, "ev_y": ev_y},
        ))

        C_Xk = shrinkage_cov(Xk, alpha=0.05)
        C_Yk = shrinkage_cov(Yk, alpha=0.05)
        W_wk = fit_orthogonal_procrustes(
            Xk @ sym_matrix_power(C_Xk, -0.5),
            Yk @ sym_matrix_power(C_Yk, -0.5),
        )
        C_Xak = shrinkage_cov(Xa_c_mod @ Vx, alpha=0.05)
        C_Yik = shrinkage_cov(Yi_c_mod @ Vy, alpha=0.05)
        rows.append(evaluate_bidirectional(
            (Xa_c_mod @ Vx) @ sym_matrix_power(C_Xak, -0.5) @ W_wk,
            (Yi_c_mod @ Vy) @ sym_matrix_power(C_Yik, -0.5),
            f"PCA-{k} + Whitening Procrustes (Modality stats)",
            {"variant": "pca_whitening_modality", "k": k, "ev_x": ev_x, "ev_y": ev_y},
        ))

    return pd.DataFrame(rows)


def run_anchor_count_ablations_bidir(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
) -> pd.DataFrame:
    total_n = len(X_text)
    n_values = sorted({min(n, total_n) for n in [100, 250, 500, 1000, 2000, 4000, 6000, 8000, total_n]})
    seeds = [42, 123, 2026]

    mu_Xa = X_audio.mean(axis=0, keepdims=True)
    mu_Yi = Y_image.mean(axis=0, keepdims=True)
    Xa_c_mod = X_audio - mu_Xa
    Yi_c_mod = Y_image - mu_Yi

    rows: list[dict[str, Any]] = []

    def eval_subset(idx: np.ndarray, n_val: int, sampling: str, seed: int) -> None:
        Xs = X_text[idx]
        Ys = Y_text[idx]
        mu_Xs = Xs.mean(axis=0, keepdims=True)
        mu_Ys = Ys.mean(axis=0, keepdims=True)
        Xs_c = Xs - mu_Xs
        Ys_c = Ys - mu_Ys

        W_u = fit_orthogonal_procrustes(Xs, Ys)
        rows.append(evaluate_bidirectional(
            X_audio @ W_u, Y_image, f"Uncentered (N={n_val})",
            {"variant": "uncentered", "n_anchors": n_val, "sampling": sampling, "seed": seed},
        ))

        W_c = fit_orthogonal_procrustes(Xs_c, Ys_c)
        rows.append(evaluate_bidirectional(
            (X_audio - mu_Xs) @ W_c + mu_Ys, Y_image, f"Centered Anchor (N={n_val})",
            {"variant": "centered_anchor", "n_anchors": n_val, "sampling": sampling, "seed": seed},
        ))

        rows.append(evaluate_bidirectional(
            Xa_c_mod @ W_c, Yi_c_mod, f"Centered Modality (N={n_val})",
            {"variant": "centered_modality", "n_anchors": n_val, "sampling": sampling, "seed": seed},
        ))

        # Also evaluate PCA-128 (Modality Mean) when n_val >= 128
        k_eff = min(128, n_val - 1)
        _, _, Vxt = np.linalg.svd(Xs_c.astype(np.float64), full_matrices=False)
        _, _, Vyt = np.linalg.svd(Ys_c.astype(np.float64), full_matrices=False)
        Vx = Vxt[:k_eff].T.astype(np.float32)
        Vy = Vyt[:k_eff].T.astype(np.float32)
        Wk = fit_orthogonal_procrustes(Xs_c @ Vx, Ys_c @ Vy)
        rows.append(evaluate_bidirectional(
            Xa_c_mod @ Vx @ Wk, Yi_c_mod @ Vy, f"PCA-128 Modality (N={n_val})",
            {"variant": "pca128_modality", "n_anchors": n_val, "sampling": sampling, "seed": seed},
        ))

    for n_val in n_values:
        eval_subset(np.arange(n_val), n_val, "fit_order", 0)
        if n_val < total_n:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                idx = rng.choice(total_n, size=n_val, replace=False)
                eval_subset(idx, n_val, "random", seed)

    return pd.DataFrame(rows)


def run_calibration_split_bidir(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    cal_size: int = 1000,
    seeds: list[int] | None = None,
    cal_sweep_sizes: list[int] | None = None,
    pca_ks: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if seeds is None:
        seeds = [42, 123, 2026, 7, 99]
    if cal_sweep_sizes is None:
        cal_sweep_sizes = [25, 50, 100, 250, 500, 1000]
    if pca_ks is None:
        pca_ks = [128, 192]

    n_total = len(X_audio)
    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt

    W_unc = fit_orthogonal_procrustes(X_text, Y_text)
    W_cen = fit_orthogonal_procrustes(Xt_c, Yt_c)

    _, _, Vxt = np.linalg.svd(Xt_c.astype(np.float64), full_matrices=False)
    _, _, Vyt = np.linalg.svd(Yt_c.astype(np.float64), full_matrices=False)
    Vx_full = Vxt.T.astype(np.float32)
    Vy_full = Vyt.T.astype(np.float32)

    pca_maps = {}
    for k in pca_ks:
        Vx = Vx_full[:, :k]
        Vy = Vy_full[:, :k]
        Wk = fit_orthogonal_procrustes(Xt_c @ Vx, Yt_c @ Vy)
        pca_maps[k] = (Vx, Vy, Wk)

    def eval_group(
        Xa_eval: np.ndarray,
        Yi_eval: np.ndarray,
        mu_Xa: np.ndarray,
        mu_Yi: np.ndarray,
        regime: str,
        seed: int,
        n_cal: int,
        n_test: int,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        Xa_c = Xa_eval - mu_Xa
        Yi_c = Yi_eval - mu_Yi
        base = {"regime": regime, "seed": seed, "n_cal": n_cal, "n_test": n_test}
        out.append(evaluate_bidirectional(
            Xa_c @ W_cen, Yi_c, f"512d_centered_zero | {regime}",
            {**base, "arch": "512d_centered_zero", "k": 512},
        ))
        for k in pca_ks:
            Vx, Vy, Wk = pca_maps[k]
            out.append(evaluate_bidirectional(
                Xa_c @ Vx @ Wk, Yi_c @ Vy, f"pca{k}_kspace | {regime}",
                {**base, "arch": f"pca{k}_kspace", "k": k},
            ))
        return out

    split_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        cal_idx = perm[:cal_size]
        test_idx = perm[cal_size:]
        n_test = len(test_idx)

        Xa_cal, Yi_cal = X_audio[cal_idx], Y_image[cal_idx]
        Xa_test, Yi_test = X_audio[test_idx], Y_image[test_idx]

        mu_Xa_cal = Xa_cal.mean(axis=0, keepdims=True)
        mu_Yi_cal = Yi_cal.mean(axis=0, keepdims=True)
        mu_Xa_test = Xa_test.mean(axis=0, keepdims=True)
        mu_Yi_test = Yi_test.mean(axis=0, keepdims=True)

        split_rows.append(evaluate_bidirectional(
            Xa_test @ W_unc, Yi_test, "512d_uncentered | baseline_4000",
            {"regime": "baseline_uncentered_4000", "seed": seed, "n_cal": 0, "n_test": n_test, "arch": "512d_uncentered", "k": 512},
        ))
        split_rows.append(evaluate_bidirectional(
            (Xa_test - mu_Xt) @ W_cen + mu_Yt, Yi_test, "512d_anchor_mean | baseline_4000",
            {"regime": "baseline_anchor_mean_4000", "seed": seed, "n_cal": 0, "n_test": n_test, "arch": "512d_anchor_mean", "k": 512},
        ))
        split_rows.extend(eval_group(
            Xa_test, Yi_test, mu_Xa_cal, mu_Yi_cal,
            "inductive_cal1000_test4000", seed, cal_size, n_test,
        ))
        split_rows.extend(eval_group(
            Xa_test, Yi_test, mu_Xa_test, mu_Yi_test,
            "transductive_oracle_test4000", seed, n_test, n_test,
        ))

        for n_sub in cal_sweep_sizes:
            mu_Xa_sub = Xa_cal[:n_sub].mean(axis=0, keepdims=True)
            mu_Yi_sub = Yi_cal[:n_sub].mean(axis=0, keepdims=True)
            sweep_rows.extend(eval_group(
                Xa_test, Yi_test, mu_Xa_sub, mu_Yi_sub,
                f"inductive_cal{n_sub}_test4000", seed, n_sub, n_test,
            ))

    return pd.DataFrame(split_rows), pd.DataFrame(sweep_rows)


def main() -> None:
    t0 = time.time()
    cache_dir = Path("outputs/embeddings")
    out_dir = Path("outputs/bidirectional")
    out_dir.mkdir(parents=True, exist_ok=True)

    a = np.load(cache_dir / "anchor_embeddings.npz")
    f = np.load(cache_dir / "flickr_embeddings.npz")
    X_text, Y_text = a["X_text"], a["Y_text"]
    X_audio, Y_image = f["X_audio"], f["Y_image"]
    print(f"Loaded local embeddings: anchors={X_text.shape}, flickr={X_audio.shape}")

    df_moments = run_moment_ablations_bidir(X_text, Y_text, X_audio, Y_image)
    df_moments.to_csv(out_dir / "ablation_moments_bidir.csv", index=False)
    print(f"[1/4] Moment ablations done ({time.time() - t0:.1f}s)")

    df_pca = run_pca_k_ablations_bidir(X_text, Y_text, X_audio, Y_image)
    df_pca.to_csv(out_dir / "ablation_pca_k_bidir.csv", index=False)
    print(f"[2/4] PCA-k ablations done ({time.time() - t0:.1f}s)")

    df_anchor = run_anchor_count_ablations_bidir(X_text, Y_text, X_audio, Y_image)
    df_anchor.to_csv(out_dir / "ablation_anchor_n_bidir.csv", index=False)
    print(f"[3/4] Anchor-N ablations done ({time.time() - t0:.1f}s)")

    df_split, df_sweep = run_calibration_split_bidir(X_text, Y_text, X_audio, Y_image)
    df_split.to_csv(out_dir / "calibration_split_bidir.csv", index=False)
    df_sweep.to_csv(out_dir / "calibration_ncal_sweep_bidir.csv", index=False)

    metrics = ["a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]
    sum_split = df_split.groupby(["arch", "regime", "n_cal", "n_test"], as_index=False)[metrics].agg(["mean", "std"])
    sum_split.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in sum_split.columns.to_flat_index()]
    sum_split.to_csv(out_dir / "calibration_split_summary_bidir.csv", index=False)
    print(f"[4/4] Calibration split done ({time.time() - t0:.1f}s)")

    # Print concise summary tables
    print("\n=== FULL 5,000 BENCHMARK (Selected Key Methods) ===")
    key_m = df_moments[df_moments["family"] == "1_centering"][["method", "a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]]
    key_p = df_pca[(df_pca["variant"] == "pca_modality_mean_kspace") & (df_pca["k"].isin([128, 192]))][["method", "a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]]
    print(pd.concat([key_m, key_p], ignore_index=True).to_string(index=False))

    print("\n=== CALIBRATION SPLIT 4,000 TEST (Mean across 5 seeds) ===")
    cols = ["arch", "regime", "a2i_r1_mean", "a2i_r5_mean", "a2i_map_mean", "i2a_r1_mean", "i2a_r5_mean", "i2a_map_mean"]
    print(sum_split[cols].to_string(index=False))

    with open(out_dir / "summary_bidir.json", "w", encoding="utf-8") as fh:
        json.dump({"runtime_sec": round(time.time() - t0, 2)}, fh, indent=2)


if __name__ == "__main__":
    main()
