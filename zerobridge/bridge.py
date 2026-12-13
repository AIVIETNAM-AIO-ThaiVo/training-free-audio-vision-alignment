"""Core closed-form training-free bridges between frozen contrastive encoders.

Implements ZeroBridge (modality-mean centering + top-k centered cross-covariance
projection, xcov-k) alongside training-free baselines (Naive OP, Full-OP,
PCA-k OP, and 5-fold CV Regularized CCA).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def fit_xcov(x: np.ndarray, y: np.ndarray, k: int = 128) -> dict[str, Any]:
    """Top-k singular vectors of cross-covariance X^T Y (reproduces OP at k = d)."""
    t0 = time.perf_counter()
    u, s, vt = np.linalg.svd(x.astype(np.float64).T @ y.astype(np.float64), full_matrices=False)
    k_eff = min(k, int(np.sum(s > 1e-8)))
    return {
        "W_x": u[:, :k_eff].astype(np.float32),
        "W_y": vt[:k_eff, :].T.astype(np.float32),
        "singular_values": s[:k_eff].astype(np.float32),
        "fit_sec": time.perf_counter() - t0,
    }


def fit_full_op(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Full-rank Orthogonal Procrustes W = U V^T."""
    t0 = time.perf_counter()
    u, _, vt = np.linalg.svd(x.astype(np.float64).T @ y.astype(np.float64), full_matrices=False)
    return {
        "W_x": (u @ vt).astype(np.float32),
        "W_y": np.eye(y.shape[1], dtype=np.float32),
        "fit_sec": time.perf_counter() - t0,
    }


def fit_pca_op(x: np.ndarray, y: np.ndarray, k: int = 128) -> dict[str, Any]:
    """Orthogonal Procrustes between per-encoder top-k principal subspaces."""
    t0 = time.perf_counter()
    _, _, vxt = np.linalg.svd(x.astype(np.float64), full_matrices=False)
    _, _, vyt = np.linalg.svd(y.astype(np.float64), full_matrices=False)
    vx, vy = vxt[:k, :].T, vyt[:k, :].T
    u, _, vt = np.linalg.svd((x.astype(np.float64) @ vx).T @ (y.astype(np.float64) @ vy), full_matrices=False)
    return {
        "W_x": (vx @ (u @ vt)).astype(np.float32),
        "W_y": vy.astype(np.float32),
        "fit_sec": time.perf_counter() - t0,
    }


def _fit_cca_gamma(x64: np.ndarray, y64: np.ndarray, gamma: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = x64.shape[0]
    cxx = (x64.T @ x64) / n + gamma * np.eye(x64.shape[1])
    cyy = (y64.T @ y64) / n + gamma * np.eye(y64.shape[1])
    cxy = (x64.T @ y64) / n
    ex, vx = np.linalg.eigh(cxx)
    ey, vy = np.linalg.eigh(cyy)
    cxx_is = (vx * (np.maximum(ex, 1e-12) ** -0.5)) @ vx.T
    cyy_is = (vy * (np.maximum(ey, 1e-12) ** -0.5)) @ vy.T
    u, _, vt = np.linalg.svd(cxx_is @ cxy @ cyy_is, full_matrices=False)
    return cxx_is @ u[:, :k], cyy_is @ vt[:k, :].T


def fit_reg_cca(
    x: np.ndarray,
    y: np.ndarray,
    k: int = 128,
    gamma_grid: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    seed: int = 42,
) -> dict[str, Any]:
    """Regularized CCA with 5-fold cross-validation of ridge gamma on anchors."""
    t0 = time.perf_counter()
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(x64)), 5)
    best_gamma, best_score = gamma_grid[0], -1.0
    for gamma in gamma_grid:
        scores = []
        for f in range(5):
            val_idx = folds[f]
            tr_idx = np.concatenate([folds[j] for j in range(5) if j != f])
            wx, wy = _fit_cca_gamma(x64[tr_idx], y64[tr_idx], gamma, k)
            px = l2_normalize(x64[val_idx] @ wx)
            py_ = l2_normalize(y64[val_idx] @ wy)
            sim = px @ py_.T
            d = np.diag(sim)
            r1 = 1.0 / (np.sum(sim > d[:, None], axis=1) + 1)
            r2 = 1.0 / (np.sum(sim > d[None, :], axis=0) + 1)
            scores.append(0.5 * float(r1.mean() + r2.mean()))
        mean_score = float(np.mean(scores))
        if mean_score > best_score:
            best_score, best_gamma = mean_score, gamma
    wx, wy = _fit_cca_gamma(x64, y64, best_gamma, k)
    return {
        "W_x": wx.astype(np.float32),
        "W_y": wy.astype(np.float32),
        "gamma": best_gamma,
        "fit_sec": time.perf_counter() - t0,
    }


@dataclass
class ZeroBridge:
    """Training-free cross-modal bridge: modality-mean centering + xcov-k."""

    k: int = 128
    center: bool = True
    U_k: np.ndarray | None = None
    V_k: np.ndarray | None = None
    mu_a: np.ndarray | None = None
    mu_v: np.ndarray | None = None
    fit_sec: float = 0.0

    def fit(self, X_anchors: np.ndarray, Y_anchors: np.ndarray) -> "ZeroBridge":
        """Fit xcov-k projection matrices (U_k, V_k) from shared-modality text anchors."""
        X = np.asarray(X_anchors, dtype=np.float32)
        Y = np.asarray(Y_anchors, dtype=np.float32)
        if self.center:
            X = X - X.mean(axis=0, keepdims=True)
            Y = Y - Y.mean(axis=0, keepdims=True)
        res = fit_xcov(X, Y, k=self.k)
        self.U_k = res["W_x"]
        self.V_k = res["W_y"]
        self.fit_sec = float(res["fit_sec"])
        return self

    def calibrate(self, audio_buffer: np.ndarray, image_buffer: np.ndarray) -> "ZeroBridge":
        """Estimate per-modality centroids from unlabeled, unpaired buffers."""
        self.mu_a = np.asarray(audio_buffer, dtype=np.float32).mean(axis=0, keepdims=True)
        self.mu_v = np.asarray(image_buffer, dtype=np.float32).mean(axis=0, keepdims=True)
        return self

    def project_audio(self, audio_embeds: np.ndarray) -> np.ndarray:
        """Center (if enabled) and project audio embeddings into the k-d bridge space."""
        if self.U_k is None:
            raise RuntimeError("Call .fit(X_anchors, Y_anchors) before projecting.")
        a = np.asarray(audio_embeds, dtype=np.float32)
        if self.center:
            mu = self.mu_a if self.mu_a is not None else a.mean(axis=0, keepdims=True)
            a = a - mu
        return l2_normalize(a @ self.U_k)

    def project_image(self, image_embeds: np.ndarray) -> np.ndarray:
        """Center (if enabled) and project image embeddings into the k-d bridge space."""
        if self.V_k is None:
            raise RuntimeError("Call .fit(X_anchors, Y_anchors) before projecting.")
        v = np.asarray(image_embeds, dtype=np.float32)
        if self.center:
            mu = self.mu_v if self.mu_v is not None else v.mean(axis=0, keepdims=True)
            v = v - mu
        return l2_normalize(v @ self.V_k)

    def score(self, audio_embeds: np.ndarray, image_embeds: np.ndarray) -> np.ndarray:
        """Compute plain cosine similarity matrix S[i, j] = s(a_i, v_j)."""
        return self.project_audio(audio_embeds) @ self.project_image(image_embeds).T
