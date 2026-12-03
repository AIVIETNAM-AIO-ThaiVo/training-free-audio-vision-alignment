from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from umap import UMAP

from src.procrustes_ablation import l2_normalize_rows


def compute_cone_stats(X: np.ndarray, rng: np.random.Generator, n_pairs: int = 20000) -> dict[str, float]:
    Xn = l2_normalize_rows(X)
    mean_vec = Xn.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    i1 = rng.integers(0, len(Xn), size=n_pairs)
    i2 = rng.integers(0, len(Xn), size=n_pairs)
    mask = i1 != i2
    cos_pairs = np.sum(Xn[i1[mask]] * Xn[i2[mask]], axis=1)

    # Effective rank (participation ratio of eigenvalues of centered covariance)
    Xc = Xn - mean_vec[None, :]
    _, s, _ = np.linalg.svd(Xc.astype(np.float64), full_matrices=False)
    eig = s ** 2
    p = eig / np.sum(eig)
    eff_rank_pr = float((np.sum(eig) ** 2) / np.sum(eig ** 2))
    eff_rank_entropy = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))
    top10_var = float(np.sum(p[:10]))
    top50_var = float(np.sum(p[:50]))

    return {
        "mean_vector_norm": mean_norm,
        "mean_pairwise_cosine": float(np.mean(cos_pairs)),
        "std_pairwise_cosine": float(np.std(cos_pairs)),
        "effective_rank_pr": eff_rank_pr,
        "effective_rank_entropy": eff_rank_entropy,
        "top10_var_ratio": top10_var,
        "top50_var_ratio": top50_var,
    }


def compute_modality_gap_metrics(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    saved_preds: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)

    def gap_between(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
        An = l2_normalize_rows(A)
        Bn = l2_normalize_rows(B)
        mu_a = An.mean(axis=0)
        mu_b = Bn.mean(axis=0)
        l2_dist = float(np.linalg.norm(mu_a - mu_b))
        cos_cent = float(np.dot(mu_a, mu_b) / (np.linalg.norm(mu_a) * np.linalg.norm(mu_b) + 1e-12))
        # Centroid-to-centroid Euclidean vs mean spread
        spread_a = float(np.mean(np.linalg.norm(An - mu_a, axis=1)))
        spread_b = float(np.mean(np.linalg.norm(Bn - mu_b, axis=1)))
        return {
            "centroid_l2_distance": l2_dist,
            "centroid_cosine": cos_cent,
            "mean_radius_A": spread_a,
            "mean_radius_B": spread_b,
            "gap_to_radius_ratio": l2_dist / (0.5 * (spread_a + spread_b) + 1e-12),
        }

    metrics: dict[str, Any] = {
        "cone_stats": {
            "clap_text_anchors": compute_cone_stats(X_text, rng),
            "clap_audio_flickr": compute_cone_stats(X_audio, rng),
            "clip_text_anchors": compute_cone_stats(Y_text, rng),
            "clip_image_flickr": compute_cone_stats(Y_image, rng),
        },
        "within_encoder_gaps": {
            "clap_audio_vs_text": gap_between(X_audio, X_text),
            "clip_image_vs_text": gap_between(Y_image, Y_text),
        },
        "cross_modal_mapped_gaps": {},
    }

    for key, pred in saved_preds.items():
        if key.endswith("_tgt"):
            continue
        tgt = saved_preds.get(f"{key}_tgt", Y_image if key != "centered_modality_zero" else (Y_image - Y_image.mean(axis=0, keepdims=True)))
        metrics["cross_modal_mapped_gaps"][key] = gap_between(pred, tgt)

    # Singular value spectra (normalized variance ratios) for plotting
    spectra = {}
    for name, mat in [
        ("clap_text", X_text),
        ("clap_audio", X_audio),
        ("clip_text", Y_text),
        ("clip_image", Y_image),
    ]:
        mc = mat - mat.mean(axis=0, keepdims=True)
        _, s, _ = np.linalg.svd(mc.astype(np.float64), full_matrices=False)
        eig = s ** 2
        spectra[f"eig_{name}"] = (eig / np.sum(eig)).astype(np.float32)

    return metrics, spectra


def run_umap_2d(matrix: np.ndarray, metric: str = "cosine", n_neighbors: int = 30, min_dist: float = 0.15, seed: int = 42) -> np.ndarray:
    reducer = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=seed,
        n_jobs=1,
    )
    return reducer.fit_transform(matrix).astype(np.float32)


def compute_all_umaps(
    X_text: np.ndarray,
    Y_text: np.ndarray,
    X_audio: np.ndarray,
    Y_image: np.ndarray,
    saved_preds: dict[str, np.ndarray],
    n_text_sample: int = 2000,
    n_pair_sample: int = 2000,
) -> dict[str, np.ndarray]:
    """
    Compute UMAP 2D projections for:
    1. Within-CLAP modality gap (CLAP audio vs CLAP text): raw & per-modality centered
    2. Within-CLIP modality gap (CLIP image vs CLIP text): raw & per-modality centered
    3. Flickr benchmark standalone structure (all 5000 audio & all 5000 image)
    4. Cross-modal mapped audio vs true CLIP image (uncentered, centered-anchor, modality-centered, whitening/CORAL)
    """
    rng = np.random.default_rng(42)
    text_idx = np.sort(rng.choice(len(X_text), size=min(n_text_sample, len(X_text)), replace=False))
    pair_idx = np.sort(rng.choice(len(X_audio), size=min(n_pair_sample, len(X_audio)), replace=False))

    Xt_s = X_text[text_idx]
    Yt_s = Y_text[text_idx]
    Xa_s = X_audio[pair_idx]
    Yi_s = Y_image[pair_idx]

    out: dict[str, np.ndarray] = {
        "text_sample_idx": text_idx,
        "pair_sample_idx": pair_idx,
    }

    print("[UMAP] 1/6 Within-CLAP gap (raw & centered)...")
    out["umap_clap_gap_raw"] = run_umap_2d(np.vstack([Xa_s, Xt_s]), metric="cosine")
    Xa_sc = l2_normalize_rows(Xa_s - X_audio.mean(axis=0, keepdims=True))
    Xt_sc = l2_normalize_rows(Xt_s - X_text.mean(axis=0, keepdims=True))
    out["umap_clap_gap_centered"] = run_umap_2d(np.vstack([Xa_sc, Xt_sc]), metric="cosine")

    print("[UMAP] 2/6 Within-CLIP gap (raw & centered)...")
    out["umap_clip_gap_raw"] = run_umap_2d(np.vstack([Yi_s, Yt_s]), metric="cosine")
    Yi_sc = l2_normalize_rows(Yi_s - Y_image.mean(axis=0, keepdims=True))
    Yt_sc = l2_normalize_rows(Yt_s - Y_text.mean(axis=0, keepdims=True))
    out["umap_clip_gap_centered"] = run_umap_2d(np.vstack([Yi_sc, Yt_sc]), metric="cosine")

    print("[UMAP] 3/6 Flickr-SoundNet full benchmark structure (Audio & Image)...")
    out["umap_flickr_audio_full"] = run_umap_2d(X_audio, metric="cosine")
    out["umap_flickr_image_full"] = run_umap_2d(Y_image, metric="cosine")

    print("[UMAP] 4/6 Cross-modal mapped vs CLIP image: Uncentered Procrustes...")
    out["umap_mapped_uncentered"] = run_umap_2d(
        np.vstack([l2_normalize_rows(saved_preds["uncentered"][pair_idx]), Yi_s]),
        metric="cosine",
    )

    print("[UMAP] 5/6 Cross-modal mapped vs CLIP image: Centered Procrustes (Anchor Mean)...")
    out["umap_mapped_centered_anchor"] = run_umap_2d(
        np.vstack([l2_normalize_rows(saved_preds["centered_anchor"][pair_idx]), Yi_s]),
        metric="cosine",
    )

    print("[UMAP] 6/6 Cross-modal mapped vs CLIP image: Modality-Centered + CORAL/Whitening...")
    out["umap_mapped_coral_modality"] = run_umap_2d(
        np.vstack([l2_normalize_rows(saved_preds["coral_modality_a01"][pair_idx]), Yi_s]),
        metric="cosine",
    )
    out["umap_mapped_whitening_modality"] = run_umap_2d(
        np.vstack([
            l2_normalize_rows(saved_preds["whitening_modality_a01"][pair_idx]),
            l2_normalize_rows(saved_preds["whitening_modality_a01_tgt"][pair_idx]),
        ]),
        metric="cosine",
    )

    return out
