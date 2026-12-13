"""Retrieval evaluation metrics, hubness skewness, and paired permutation tests."""
from __future__ import annotations

from typing import Any

import numpy as np


def topk_hubness_skewness(sim: np.ndarray, k_occ: int = 10) -> tuple[float, int]:
    """Skewness and max of gallery top-k occurrence counts (rows=queries, cols=gallery)."""
    n = sim.shape[0]
    k = min(k_occ, n - 1)
    top = np.argpartition(sim, -k, axis=1)[:, -k:]
    counts = np.bincount(top.ravel(), minlength=sim.shape[1]).astype(np.float64)
    mu, sd = counts.mean(), counts.std()
    skew = float(np.mean(((counts - mu) / (sd + 1e-12)) ** 3)) if sd > 1e-12 else 0.0
    return skew, int(counts.max())


def eval_retrieval(sim_a2i: np.ndarray, sim_i2a: np.ndarray | None = None) -> dict[str, Any]:
    """Compute 1-to-1 A2I and I2A R@1, R@5, mAP (%), hubness skewness, and per-query RR."""
    if sim_i2a is None:
        sim_i2a = sim_a2i.T

    d_a2i = np.diag(sim_a2i)
    rank_a2i = np.sum(sim_a2i > d_a2i[:, None], axis=1) + 1
    rr_a2i = 1.0 / rank_a2i

    d_i2a = np.diag(sim_i2a)
    rank_i2a = np.sum(sim_i2a > d_i2a[:, None], axis=1) + 1
    rr_i2a = 1.0 / rank_i2a

    skew_a2i, max_hub_a2i = topk_hubness_skewness(sim_a2i, k_occ=10)
    skew_i2a, max_hub_i2a = topk_hubness_skewness(sim_i2a, k_occ=10)
    map_a2i = float(rr_a2i.mean() * 100.0)
    map_i2a = float(rr_i2a.mean() * 100.0)
    return {
        "r1_a2i": float((rank_a2i == 1).mean() * 100.0),
        "r5_a2i": float((rank_a2i <= 5).mean() * 100.0),
        "map_a2i": map_a2i,
        "skew_a2i": skew_a2i,
        "max_hub_a2i": max_hub_a2i,
        "r1_i2a": float((rank_i2a == 1).mean() * 100.0),
        "r5_i2a": float((rank_i2a <= 5).mean() * 100.0),
        "map_i2a": map_i2a,
        "skew_i2a": skew_i2a,
        "max_hub_i2a": max_hub_i2a,
        "map_mean": 0.5 * (map_a2i + map_i2a),
        "rr_a2i": rr_a2i,
        "rr_i2a": rr_i2a,
    }


def paired_sign_flip_p(
    rr_a: np.ndarray, rr_b: np.ndarray, n_perm: int = 10000, seed: int = 42
) -> float:
    """Two-sided paired sign-flip permutation test on per-query reciprocal ranks."""
    diff = (rr_a - rr_b).astype(np.float64)
    obs = abs(float(diff.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    n, exceed, batch = len(diff), 0, 1000
    for _ in range(n_perm // batch):
        signs = rng.choice([-1.0, 1.0], size=(batch, n))
        exceed += int(np.sum(np.abs(signs @ diff) / n >= obs))
    return float((exceed + 1) / (n_perm + 1))
