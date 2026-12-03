from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.embed_extract import extract_anchor_embeddings, extract_flickr_embeddings
from src.procrustes_ablation import (
    run_anchor_count_ablations,
    run_moment_ablations,
    run_pca_k_ablations,
)
from src.umap_modality_gap import compute_all_umaps, compute_modality_gap_metrics


def main() -> None:
    t0 = time.time()
    input_root = Path("/kaggle/input")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Starting Procrustes Ablation & UMAP Modality-Gap Experiment ===")
    print(f"Device: {device}, CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Extract embeddings for basic anchors and Flickr-SoundNet benchmark
    t1 = time.time()
    X_text, Y_text, anchors_df = extract_anchor_embeddings(input_root, out_dir / "cache", device=device)
    print(f"[Timer] Anchor embeddings: {time.time() - t1:.1f}s")

    t2 = time.time()
    X_audio, Y_image, flickr_df = extract_flickr_embeddings(input_root, out_dir / "cache", device=device)
    print(f"[Timer] Flickr-SoundNet embeddings: {time.time() - t2:.1f}s")

    # Save compact metadata for local plotting
    flickr_df[["pair_id", "xml_label", "folder_group"]].to_csv(out_dir / "flickr_pairs_meta.csv", index=False)
    cols = [c for c in ["anchor_id", "fit_order", "semantic_family"] if c in anchors_df.columns]
    anchors_df[cols].to_csv(out_dir / "anchors_meta.csv", index=False)

    # 2. Ablation 1: Centering & 2nd-moment alignment (Whitening / CORAL)
    t3 = time.time()
    df_moments, saved_preds = run_moment_ablations(X_text, Y_text, X_audio, Y_image)
    df_moments.to_csv(out_dir / "ablation_moments.csv", index=False)
    print("\n=== ABLATION 1: Centering & 2nd-Moment (Whitening/CORAL) ===")
    print(df_moments[["method", "recall_at_1", "recall_at_5", "recall_at_10", "mrr", "median_rank", "mean_cosine"]].to_string(index=False))
    print(f"[Timer] Ablation 1: {time.time() - t3:.1f}s")

    # 3. Ablation 2: PCA k-dim Procrustes
    t4 = time.time()
    df_pca = run_pca_k_ablations(X_text, Y_text, X_audio, Y_image)
    df_pca.to_csv(out_dir / "ablation_pca_k.csv", index=False)
    print("\n=== ABLATION 2: PCA k-dim Procrustes ===")
    print(df_pca[["method", "k", "ev_x", "ev_y", "recall_at_1", "recall_at_5", "recall_at_10", "mrr", "median_rank"]].to_string(index=False))
    print(f"[Timer] Ablation 2: {time.time() - t4:.1f}s")

    # 4. Ablation 3: Anchor sentence count N
    t5 = time.time()
    df_anchor_n = run_anchor_count_ablations(X_text, Y_text, X_audio, Y_image)
    df_anchor_n.to_csv(out_dir / "ablation_anchor_n.csv", index=False)
    print("\n=== ABLATION 3: Anchor Count N (fit_order prefix) ===")
    sub_fo = df_anchor_n[df_anchor_n["sampling"] == "fit_order"]
    print(sub_fo[["variant", "n_anchors", "recall_at_1", "recall_at_5", "recall_at_10", "mrr", "median_rank"]].to_string(index=False))
    print(f"[Timer] Ablation 3: {time.time() - t5:.1f}s")

    # 5. Modality Gap Quantitative Diagnostics & UMAP 2D projections
    t6 = time.time()
    gap_metrics, spectra = compute_modality_gap_metrics(X_text, Y_text, X_audio, Y_image, saved_preds)
    with open(out_dir / "modality_gap_metrics.json", "w", encoding="utf-8") as f:
        json.dump(gap_metrics, f, indent=2)
    print("\n=== MODALITY GAP METRICS ===")
    print(json.dumps(gap_metrics, indent=2))

    umap_dict = compute_all_umaps(X_text, Y_text, X_audio, Y_image, saved_preds)
    np.savez_compressed(out_dir / "umap_and_spectra.npz", **umap_dict, **spectra)
    print(f"[Timer] Modality gap & UMAPs: {time.time() - t6:.1f}s")

    # Remove large embedding cache from outputs/ so KRun downloads cleanly and fast
    cache_dir = out_dir / "cache"
    if cache_dir.exists():
        for fpath in cache_dir.iterdir():
            fpath.unlink(missing_ok=True)
        cache_dir.rmdir()

    summary = {
        "total_runtime_sec": round(time.time() - t0, 2),
        "n_anchors": int(len(X_text)),
        "n_flickr_pairs": int(len(X_audio)),
        "best_moment_method": df_moments.sort_values("mrr", ascending=False).iloc[0].to_dict(),
        "best_pca_method": df_pca.sort_values("mrr", ascending=False).iloc[0].to_dict(),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n=== ALL DONE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
