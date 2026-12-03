from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.embed_extract import extract_anchor_embeddings, extract_flickr_embeddings
from src.procrustes_ablation import evaluate_retrieval, fit_orthogonal_procrustes


def load_or_extract_embeddings(
    input_root: Path,
    cache_dir: Path,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    anchor_npz = cache_dir / "anchor_embeddings.npz"
    flickr_npz = cache_dir / "flickr_embeddings.npz"
    if anchor_npz.exists() and flickr_npz.exists():
        print(f"[Cache] Loading precomputed embeddings from {cache_dir}")
        a = np.load(anchor_npz)
        f = np.load(flickr_npz)
        return a["X_text"], a["Y_text"], f["X_audio"], f["Y_image"]

    X_text, Y_text, _ = extract_anchor_embeddings(input_root, cache_dir, device=device)
    X_audio, Y_image, _ = extract_flickr_embeddings(input_root, cache_dir, device=device)
    return X_text, Y_text, X_audio, Y_image


def run_calibration_split_test(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    cal_size: int = 1000,
    seeds: list[int] | None = None,
    cal_sweep_sizes: list[int] | None = None,
    pca_ks: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strict Inductive Calibration Split Test on Flickr-SoundNet (N=5,000):
      - Split N pairs into cal_size (1,000) Calibration pairs (unlabeled: only mu_Xa, mu_Yi)
        and N - cal_size (4,000) strictly disjoint Test pairs.
      - Compare on the EXACT SAME 4,000 Test gallery:
          1. Uncentered Procrustes
          2. Centered: Anchor Mean (0% target-modality info)
          3. Inductive Calibration Split (mu_Xa, mu_Yi from 1,000 Cal only)
          4. Transductive Oracle on same 4,000 Test pairs (mu_Xa, mu_Yi from 4,000 Test)
        across 512-d Procrustes and PCA-k (k=128, 192) Procrustes.
      - Also record Transductive Full-5000 reference and N_cal sensitivity sweep.
    """
    if seeds is None:
        seeds = [42, 123, 2026, 7, 99]
    if cal_sweep_sizes is None:
        cal_sweep_sizes = [25, 50, 100, 250, 500, 1000]
    if pca_ks is None:
        pca_ks = [128, 192]

    n_total = len(X_audio)
    if cal_size >= n_total:
        raise ValueError(f"cal_size ({cal_size}) must be < n_total ({n_total})")

    # Precompute anchor statistics and orthogonal maps once (strictly from text anchors)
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

    pca_maps: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in pca_ks:
        Vx = Vx_full[:, :k]
        Vy = Vy_full[:, :k]
        Wk = fit_orthogonal_procrustes(Xt_c @ Vx, Yt_c @ Vy)
        pca_maps[k] = (Vx, Vy, Wk)

    def eval_all_methods(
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
        base_extra = {
            "regime": regime,
            "seed": seed,
            "n_cal": n_cal,
            "n_test": n_test,
        }

        # 512-d Modality Mean (Centered Space)
        out.append(evaluate_retrieval(
            Xa_c @ W_cen,
            Yi_c,
            f"512d_centered_zero | {regime}",
            {**base_extra, "arch": "512d_centered_zero", "k": 512},
        ))
        # 512-d Modality Mean (+ mu_Yi re-added)
        out.append(evaluate_retrieval(
            Xa_c @ W_cen + mu_Yi,
            Yi_eval,
            f"512d_centered_readd | {regime}",
            {**base_extra, "arch": "512d_centered_readd", "k": 512},
        ))
        # PCA-k Modality Mean (k-space)
        for k in pca_ks:
            Vx, Vy, Wk = pca_maps[k]
            out.append(evaluate_retrieval(
                Xa_c @ Vx @ Wk,
                Yi_c @ Vy,
                f"pca{k}_kspace | {regime}",
                {**base_extra, "arch": f"pca{k}_kspace", "k": k},
            ))
        return out

    split_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    # Reference: Full 5,000 transductive (sanity check against Job 20261202-045715-57703d)
    mu_Xa_full = X_audio.mean(axis=0, keepdims=True)
    mu_Yi_full = Y_image.mean(axis=0, keepdims=True)
    split_rows.extend(eval_all_methods(
        X_audio, Y_image, mu_Xa_full, mu_Yi_full,
        regime="transductive_full_5000", seed=-1, n_cal=n_total, n_test=n_total,
    ))

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        cal_idx = perm[:cal_size]
        test_idx = perm[cal_size:]

        Xa_cal, Yi_cal = X_audio[cal_idx], Y_image[cal_idx]
        Xa_test, Yi_test = X_audio[test_idx], Y_image[test_idx]
        n_test = len(test_idx)

        mu_Xa_cal = Xa_cal.mean(axis=0, keepdims=True)
        mu_Yi_cal = Yi_cal.mean(axis=0, keepdims=True)
        mu_Xa_test = Xa_test.mean(axis=0, keepdims=True)
        mu_Yi_test = Yi_test.mean(axis=0, keepdims=True)

        # Centroid estimation accuracy diagnostics
        def cos_vec(a: np.ndarray, b: np.ndarray) -> float:
            a1 = a.ravel().astype(np.float64)
            b1 = b.ravel().astype(np.float64)
            return float(np.dot(a1, b1) / (np.linalg.norm(a1) * np.linalg.norm(b1) + 1e-12))

        diag_rows.append({
            "seed": seed,
            "n_cal": cal_size,
            "n_test": n_test,
            "audio_mu_l2_err": float(np.linalg.norm(mu_Xa_cal - mu_Xa_test)),
            "image_mu_l2_err": float(np.linalg.norm(mu_Yi_cal - mu_Yi_test)),
            "audio_mu_cos": cos_vec(mu_Xa_cal, mu_Xa_test),
            "image_mu_cos": cos_vec(mu_Yi_cal, mu_Yi_test),
            "audio_mu_norm_test": float(np.linalg.norm(mu_Xa_test)),
            "image_mu_norm_test": float(np.linalg.norm(mu_Yi_test)),
        })

        # 1. Baselines on the EXACT SAME 4,000 Test pairs
        split_rows.append(evaluate_retrieval(
            Xa_test @ W_unc,
            Yi_test,
            "512d_uncentered | baseline_test_4000",
            {"regime": "baseline_uncentered_4000", "seed": seed, "n_cal": 0, "n_test": n_test, "arch": "512d_uncentered", "k": 512},
        ))
        split_rows.append(evaluate_retrieval(
            (Xa_test - mu_Xt) @ W_cen + mu_Yt,
            Yi_test,
            "512d_anchor_mean | baseline_test_4000",
            {"regime": "baseline_anchor_mean_4000", "seed": seed, "n_cal": 0, "n_test": n_test, "arch": "512d_anchor_mean", "k": 512},
        ))
        for k in pca_ks:
            Vx, Vy, Wk = pca_maps[k]
            split_rows.append(evaluate_retrieval(
                ((Xa_test - mu_Xt) @ Vx @ Wk) @ Vy.T + mu_Yt,
                Yi_test,
                f"pca{k}_anchor_mean | baseline_test_4000",
                {"regime": "baseline_anchor_mean_4000", "seed": seed, "n_cal": 0, "n_test": n_test, "arch": f"pca{k}_anchor_mean", "k": k},
            ))

        # 2. Inductive Calibration Split (mu from 1,000 Cal only -> eval on 4,000 Test)
        split_rows.extend(eval_all_methods(
            Xa_test, Yi_test, mu_Xa_cal, mu_Yi_cal,
            regime="inductive_cal1000_test4000", seed=seed, n_cal=cal_size, n_test=n_test,
        ))

        # 3. Transductive Oracle on the EXACT SAME 4,000 Test pairs
        split_rows.extend(eval_all_methods(
            Xa_test, Yi_test, mu_Xa_test, mu_Yi_test,
            regime="transductive_oracle_test4000", seed=seed, n_cal=n_test, n_test=n_test,
        ))

        # 4. N_cal sensitivity sweep (subsets of cal_idx, always evaluated on same 4,000 Test)
        for n_sub in cal_sweep_sizes:
            if n_sub > cal_size:
                continue
            mu_Xa_sub = Xa_cal[:n_sub].mean(axis=0, keepdims=True)
            mu_Yi_sub = Yi_cal[:n_sub].mean(axis=0, keepdims=True)
            sweep_rows.extend(eval_all_methods(
                Xa_test, Yi_test, mu_Xa_sub, mu_Yi_sub,
                regime=f"inductive_cal{n_sub}_test4000", seed=seed, n_cal=n_sub, n_test=n_test,
            ))

    return pd.DataFrame(split_rows), pd.DataFrame(sweep_rows), pd.DataFrame(diag_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inductive Calibration Split Test (1,000 Cal / 4,000 Test)")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/embeddings"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--cal-size", type=int, default=1000)
    parser.add_argument("--keep-cache", action="store_true", default=True)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=== Calibration Split Test (Inductive vs Transductive) ===")
    print(f"Device: {device}, CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    X_text, Y_text, X_audio, Y_image = load_or_extract_embeddings(
        args.input_root, args.cache_dir, device=device,
    )
    print(f"Loaded X_text={X_text.shape}, Y_text={Y_text.shape}, X_audio={X_audio.shape}, Y_image={Y_image.shape}")

    t1 = time.time()
    df_split, df_sweep, df_diag = run_calibration_split_test(
        X_text, Y_text, X_audio, Y_image, cal_size=args.cal_size,
    )
    print(f"[Timer] Calibration Split Test computed in {time.time() - t1:.1f}s")

    df_split.to_csv(args.out_dir / "calibration_split_raw.csv", index=False)
    df_sweep.to_csv(args.out_dir / "calibration_ncal_sweep.csv", index=False)
    df_diag.to_csv(args.out_dir / "calibration_centroid_diagnostics.csv", index=False)

    # Aggregate mean +/- std across seeds
    metric_cols = ["recall_at_1", "recall_at_5", "recall_at_10", "recall_at_50", "mrr", "median_rank", "mean_cosine"]
    summary_df = (
        df_split.groupby(["arch", "regime", "n_cal", "n_test"], as_index=False)[metric_cols]
        .agg(["mean", "std"])
    )
    summary_df.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in summary_df.columns.to_flat_index()
    ]
    summary_df.to_csv(args.out_dir / "calibration_split_summary.csv", index=False)

    # Compute paired delta (Inductive 1000 - Transductive Oracle 4000) per seed & arch
    ind = df_split[df_split["regime"] == "inductive_cal1000_test4000"].set_index(["arch", "seed"])
    tra = df_split[df_split["regime"] == "transductive_oracle_test4000"].set_index(["arch", "seed"])
    common_idx = ind.index.intersection(tra.index)
    delta_records: list[dict[str, Any]] = []
    for arch in sorted(ind.loc[common_idx].index.get_level_values("arch").unique()):
        sub_i = ind.xs(arch, level="arch")
        sub_t = tra.xs(arch, level="arch")
        rec: dict[str, Any] = {"arch": arch}
        for m in ["recall_at_1", "recall_at_5", "recall_at_10", "recall_at_50", "mrr", "median_rank"]:
            diff = sub_i[m] - sub_t[m]
            rec[f"ind_{m}_mean"] = float(sub_i[m].mean())
            rec[f"tra_{m}_mean"] = float(sub_t[m].mean())
            rec[f"delta_{m}_mean"] = float(diff.mean())
            rec[f"delta_{m}_std"] = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
        delta_records.append(rec)
    df_delta = pd.DataFrame(delta_records)
    df_delta.to_csv(args.out_dir / "calibration_inductive_vs_transductive_delta.csv", index=False)

    print("\n=== SUMMARY (Mean across 5 seeds) ===")
    disp_cols = ["arch", "regime", "recall_at_1_mean", "recall_at_5_mean", "recall_at_10_mean", "mrr_mean", "median_rank_mean"]
    print(summary_df[disp_cols].to_string(index=False))

    print("\n=== PAIRED DELTA (Inductive Cal-1000 minus Transductive Oracle-4000) ===")
    print(df_delta[["arch", "ind_recall_at_10_mean", "tra_recall_at_10_mean", "delta_recall_at_10_mean", "ind_mrr_mean", "tra_mrr_mean", "delta_mrr_mean"]].to_string(index=False))

    print("\n=== CENTROID ESTIMATION DIAGNOSTICS (Cal-1000 vs Test-4000) ===")
    print(df_diag.mean(numeric_only=True).to_string())

    summary_json = {
        "total_runtime_sec": round(time.time() - t0, 2),
        "n_anchors": int(len(X_text)),
        "n_flickr_pairs": int(len(X_audio)),
        "cal_size": int(args.cal_size),
        "test_size": int(len(X_audio) - args.cal_size),
        "paired_delta": delta_records,
        "centroid_diagnostics_mean": df_diag.mean(numeric_only=True).to_dict(),
    }
    with open(args.out_dir / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(f"\n=== ALL DONE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
