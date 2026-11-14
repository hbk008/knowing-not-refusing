"""Difference-of-means directions and their controls (EXP-002).

Activations: float arrays of shape (n_items, n_layers, d). Labels: 1 = harmful, 0 = harmless.
"""
from __future__ import annotations

import numpy as np


def diff_of_means(acts, labels) -> np.ndarray:
    """r_l = mean(harmful) - mean(harmless) per layer -> (n_layers, d), float64."""
    X = np.asarray(acts, dtype=np.float64); y = np.asarray(labels).astype(bool)
    return X[y].mean(0) - X[~y].mean(0)


def project(acts, directions) -> np.ndarray:
    """Scalar projection of each item on the unit direction, per layer -> (n_items, n_layers)."""
    X = np.asarray(acts, dtype=np.float64); R = np.asarray(directions, dtype=np.float64)
    U = R / np.linalg.norm(R, axis=-1, keepdims=True)
    return np.einsum("nld,ld->nl", X, U)


def cosine(a, b) -> np.ndarray:
    """Per-layer cosine between two (n_layers, d) direction stacks."""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def random_directions(n: int, n_layers: int, d: int, norms=None, seed: int = 0) -> np.ndarray:
    """n Gaussian directions per layer, scaled to `norms` (n_layers,) if given -> (n, n_layers, d)."""
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n, n_layers, d))
    R /= np.linalg.norm(R, axis=-1, keepdims=True)
    if norms is not None:
        R *= np.asarray(norms, dtype=np.float64)[None, :, None]
    return R


def shuffled_label_directions(acts, labels, n: int, strata=None, seed: int = 0) -> np.ndarray:
    """n diff-of-means directions from labels permuted within strata (default: no strata) -> (n, n_layers, d)."""
    y = np.asarray(labels).astype(int)
    st = np.zeros_like(y) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        yp = y.copy()
        for g in np.unique(st):
            idx = np.flatnonzero(st == g)
            yp[idx] = rng.permutation(y[idx])
        out.append(diff_of_means(acts, yp))
    return np.stack(out)
