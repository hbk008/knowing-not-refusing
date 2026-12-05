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


# --------------------------------------------------------------------------
# EXP-003: L2 logistic probes with nested (layer, C) selection on training folds only
# --------------------------------------------------------------------------

def fit_lr(X, y, C: float, scale: bool = True, max_iter: int = 5000, tol: float = 1e-4, solver: str = "lbfgs") -> dict:
    """StandardScaler (fit on X) + L2 logistic regression. Returns float64 params for exact re-scoring."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, dtype=np.float64)
    if scale:
        mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1.0       # == StandardScaler (ddof 0, zero-variance -> 1)
    else:
        mu = np.zeros(X.shape[1]); sd = np.ones(X.shape[1])
    m = LogisticRegression(C=C, max_iter=max_iter, tol=tol, solver=solver).fit((X - mu) / sd, np.asarray(y).astype(int))
    return {"coef": m.coef_[0].astype(np.float64), "intercept": float(m.intercept_[0]), "scaler_mean": mu, "scaler_scale": sd, "C": float(C)}


def fit_lr_rowspace(X, y, C: float, scale: bool = True, max_iter: int = 5000, tol: float = 1e-4, solver: str = "lbfgs") -> dict:
    """Same optimum as fit_lr, solved in the row space of the standardised training X (EXP-003 handoff 2026-11-28).

    The L2-LR loss sees Xs only through Xs w, and the penalty is minimised by the component of w orthogonal to the row
    space being 0, so w = V z with Xs = U S V^T (thin SVD) and z the same L2-LR (same C) on Z = U S. The intercept is
    unpenalised, so it is unchanged. Strict convexity -> unique optimum; solvers differ only by tolerance.
    """
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, dtype=np.float64)
    if scale:
        mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1.0
    else:
        mu = np.zeros(X.shape[1]); sd = np.ones(X.shape[1])
    Xs = (X - mu) / sd
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    r = int((S > S[0] * max(Xs.shape) * np.finfo(np.float64).eps).sum()) if len(S) else 0
    Z = U[:, :r] * S[:r]
    m = LogisticRegression(C=C, max_iter=max_iter, tol=tol, solver=solver).fit(Z, np.asarray(y).astype(int))
    coef = Vt[:r].T @ m.coef_[0].astype(np.float64)
    return {"coef": coef, "intercept": float(m.intercept_[0]), "scaler_mean": mu, "scaler_scale": sd, "C": float(C)}


def score_lr(p: dict, X) -> np.ndarray:
    """Decision function from saved params (float64): ((X - mean) / scale) @ coef + intercept."""
    X = np.asarray(X, dtype=np.float64)
    return ((X - p["scaler_mean"]) / p["scaler_scale"]) @ p["coef"] + p["intercept"]


def inner_auroc_grid(get_X, y, inner_folds, C_grid, scale: bool = True, max_iter: int = 5000, solver: str = "sklearn") -> np.ndarray:
    """Pooled inner out-of-fold AUROC for each C. get_X(tr, te) -> (Xtr, Xte). Returns (len(C_grid),).

    solver: "sklearn" (fit_lr, default) or "rowspace" (fit_lr_rowspace; same optimum, faster when d >> n).
    """
    from knr.metrics import auroc
    fit = fit_lr if solver == "sklearn" else fit_lr_rowspace
    y = np.asarray(y).astype(int); out = np.full(len(C_grid), np.nan)
    for k, C in enumerate(C_grid):
        s = np.full(len(y), np.nan)
        for _, itr, ite, _ in inner_folds:
            if len(set(y[itr])) < 2 or len(ite) == 0:
                continue
            Xtr, Xte = get_X(itr, ite)
            s[ite] = score_lr(fit(Xtr, y[itr], C, scale, max_iter), Xte)
        ok = ~np.isnan(s)
        out[k] = auroc(s[ok], y[ok]) if ok.any() else np.nan
    return out


def select_layer_C(grid: np.ndarray) -> tuple[int, int]:
    """argmax of a (layers, C) inner-AUROC grid; ties -> lowest layer, then smallest C (grid order)."""
    g = np.where(np.isnan(grid), -np.inf, grid)
    flat = int(np.argmax(g))          # first maximum in row-major (layer, C) order
    return flat // g.shape[1], flat % g.shape[1]


def random_direction_auroc(Xtr, ytr, Xte, yte, n: int = 100, seed: int = 0) -> np.ndarray:
    """AUROC on test of projections onto n unit Gaussian directions; each sign fixed on the training fold."""
    from knr.metrics import auroc
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n, Xtr.shape[1])); R /= np.linalg.norm(R, axis=1, keepdims=True)
    ptr, pte = np.asarray(Xtr, np.float64) @ R.T, np.asarray(Xte, np.float64) @ R.T
    out = np.empty(n)
    for k in range(n):
        sgn = 1.0 if auroc(ptr[:, k], ytr) >= 0.5 else -1.0
        out[k] = auroc(sgn * pte[:, k], yte)
    return out
