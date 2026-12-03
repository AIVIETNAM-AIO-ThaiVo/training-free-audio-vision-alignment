from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.procrustes_ablation import fit_orthogonal_procrustes, fit_pca_basis
from src.run_bidirectional_benchmark import evaluate_bidirectional


def eval_anchor_set(
    anchor_name: str,
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    seeds: list[int] | None = None,
    cal_size: int = 1000,
) -> list[dict[str, Any]]:
    if seeds is None:
        seeds = [42, 123, 2026, 7, 99]

    rows: list[dict[str, Any]] = []

    mu_Xt = X_text.mean(axis=0, keepdims=True)
    mu_Yt = Y_text.mean(axis=0, keepdims=True)
    Xt_c = X_text - mu_Xt
    Yt_c = Y_text - mu_Yt

    # Fit mappings on text anchors
    W512 = fit_orthogonal_procrustes(Xt_c, Yt_c)

    Vx128 = fit_pca_basis(Xt_c, 128)
    Vy128 = fit_pca_basis(Yt_c, 128)
    W128 = fit_orthogonal_procrustes(Xt_c @ Vx128, Yt_c @ Vy128)

    Vx192 = fit_pca_basis(Xt_c, 192)
    Vy192 = fit_pca_basis(Yt_c, 192)
    W192 = fit_orthogonal_procrustes(Xt_c @ Vx192, Yt_c @ Vy192)

    configs = [
        ("OP PCA-128 (Modality Mean Zero)", "pca128", (Vx128, Vy128, W128)),
        ("OP 512-d (Modality Mean Zero)", "512d", (None, None, W512)),
        ("OP PCA-192 (Modality Mean Zero)", "pca192", (Vx192, Vy192, W192)),
    ]

    # 1. Full 5,000 gallery
    Xa_c_full = X_audio - X_audio.mean(axis=0, keepdims=True)
    Yi_c_full = Y_image - Y_image.mean(axis=0, keepdims=True)

    for label, cfg_key, (Vx, Vy, W) in configs:
        if Vx is None:
            A_map, I_tgt = Xa_c_full @ W, Yi_c_full
        else:
            A_map, I_tgt = (Xa_c_full @ Vx) @ W, Yi_c_full @ Vy
        res = evaluate_bidirectional(
            A_map,
            I_tgt,
            f"{anchor_name} | {label}",
            {
                "anchor_set": anchor_name,
                "config": label,
                "config_key": cfg_key,
                "eval_regime": "full_5000",
                "n_gallery": int(len(X_audio)),
            },
        )
        for m in ["a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]:
            res[f"{m}_std"] = 0.0
        rows.append(res)

    # 2. 5-seed 1,000 Cal / 4,000 Test inductive split
    n_total = len(X_audio)
    seed_rows: list[dict[str, Any]] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        cal_idx = perm[:cal_size]
        test_idx = perm[cal_size:]

        mu_Xa_cal = X_audio[cal_idx].mean(axis=0, keepdims=True)
        mu_Yi_cal = Y_image[cal_idx].mean(axis=0, keepdims=True)
        Xa_test_c = X_audio[test_idx] - mu_Xa_cal
        Yi_test_c = Y_image[test_idx] - mu_Yi_cal

        for label, cfg_key, (Vx, Vy, W) in configs:
            if Vx is None:
                A_map, I_tgt = Xa_test_c @ W, Yi_test_c
            else:
                A_map, I_tgt = (Xa_test_c @ Vx) @ W, Yi_test_c @ Vy
            seed_rows.append(
                evaluate_bidirectional(
                    A_map,
                    I_tgt,
                    f"{anchor_name} | {label}",
                    {
                        "anchor_set": anchor_name,
                        "config": label,
                        "config_key": cfg_key,
                        "eval_regime": "inductive_cal1000_test4000",
                        "seed": seed,
                        "n_gallery": int(len(test_idx)),
                    },
                )
            )

    df_seeds = pd.DataFrame(seed_rows)
    metrics = ["a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map", "mean_cosine"]
    for (label, cfg_key), grp in df_seeds.groupby(["config", "config_key"], sort=False):
        agg_row: dict[str, Any] = {
            "method": f"{anchor_name} | {label}",
            "anchor_set": anchor_name,
            "config": label,
            "config_key": cfg_key,
            "eval_regime": "inductive_cal1000_test4000",
            "n_gallery": 4000,
        }
        for m in metrics:
            agg_row[m] = float(grp[m].mean())
            if m != "mean_cosine":
                agg_row[f"{m}_std"] = float(grp[m].std(ddof=1))
        rows.append(agg_row)

    return rows


def main() -> None:
    emb_dir = Path("outputs/embeddings")
    out_dir = Path("outputs/paper_metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    flk = np.load(emb_dir / "flickr_embeddings.npz")
    X_audio, Y_image = flk["X_audio"], flk["Y_image"]

    basic = np.load(emb_dir / "anchor_embeddings.npz")
    desc = np.load(emb_dir / "anchor_descriptive_embeddings.npz")
    print(
        f"Loaded embeddings: flickr={X_audio.shape}, "
        f"basic={basic['X_text'].shape}, descriptive={desc['X_text'].shape}"
    )

    rows: list[dict[str, Any]] = []
    rows.extend(eval_anchor_set("Basic", basic["X_text"], basic["Y_text"], X_audio, Y_image))
    rows.extend(eval_anchor_set("Descriptive", desc["X_text"], desc["Y_text"], X_audio, Y_image))

    df = pd.DataFrame(rows)
    out_csv = out_dir / "descriptive_vs_basic_anchors.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved comparison to {out_csv}\n")

    for regime in ["full_5000", "inductive_cal1000_test4000"]:
        print(f"=== {regime.upper()} ===")
        sub = df[df["eval_regime"] == regime][
            ["config", "anchor_set", "a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]
        ].copy()
        for col in ["a2i_r1", "a2i_r5", "a2i_map", "i2a_r1", "i2a_r5", "i2a_map"]:
            sub[col] = (sub[col] * 100.0).map(lambda v: f"{v:.2f}%")
        print(sub.to_string(index=False))
        print()


if __name__ == "__main__":
    main()
