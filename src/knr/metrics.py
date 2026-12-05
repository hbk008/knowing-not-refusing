"""Metrics and resampling used by EXP-001 (chunk distances) and EXP-002 (AUROC).

All resampling takes an explicit numpy Generator seed. Units of resampling are passed in by the
caller (states/pairs for EXP-001; prompts stratified by class and source for EXP-002).
"""
from __future__ import annotations

import numpy as np


def auroc(scores, labels) -> float:
    """AUROC with ties counted as 1/2 (Mann-Whitney U / (n_pos * n_neg)). labels in {0,1}."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))          # average ranks for ties
    u = r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def bootstrap_auroc(scores, labels, strata=None, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Point AUROC and percentile CI; resamples items with replacement within each stratum.

    strata: per-item group ids (e.g. "harmful:HB", "harmless:alpaca"); default = by label.
    """
    s = np.asarray(scores, dtype=np.float64); y = np.asarray(labels).astype(int)
    st = np.asarray(strata) if strata is not None else y
    groups = [np.flatnonzero(st == g) for g in np.unique(st)]
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for b in range(n):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        vals[b] = auroc(s[idx], y[idx])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return auroc(s, y), float(lo), float(hi)


def two_stage_median_ci(values, clusters, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Median with a two-stage bootstrap CI: resample clusters, then items within each drawn cluster."""
    v = np.asarray(values, dtype=np.float64); c = np.asarray(clusters)
    ids = np.unique(c)
    members = {k: v[c == k] for k in ids}
    rng = np.random.default_rng(seed)
    meds = np.empty(n)
    for b in range(n):
        drawn = rng.choice(ids, size=len(ids), replace=True)
        meds[b] = np.median(np.concatenate([rng.choice(members[k], size=len(members[k]), replace=True) for k in drawn]))
    lo, hi = np.percentile(meds, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.median(v)), float(lo), float(hi)


def cluster_bootstrap(stat, clusters, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of stat(idx) under resampling whole clusters with replacement (EXP-003: linked groups).

    stat: function of an index array (items may repeat) -> float. Returns (point, lo, hi, n_valid).
    """
    c = np.asarray(clusters)
    ids, inv = np.unique(c, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ids))]
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for b in range(n):
        drawn = rng.integers(0, len(ids), size=len(ids))
        vals[b] = stat(np.concatenate([members[k] for k in drawn]))
    ok = vals[~np.isnan(vals)]
    lo, hi = np.percentile(ok, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if len(ok) else (np.nan, np.nan)
    return float(stat(np.arange(len(c)))), float(lo), float(hi), int(len(ok))


def cluster_bootstrap_auroc(scores, labels, clusters, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    s = np.asarray(scores, dtype=np.float64); y = np.asarray(labels).astype(int)
    return cluster_bootstrap(lambda i: auroc(s[i], y[i]), clusters, n=n, seed=seed, alpha=alpha)


def fleiss_kappa(ratings) -> float:
    """Fleiss' kappa. ratings: (n_items, n_raters) array of category labels (any hashable), no missing."""
    R = np.asarray(ratings, dtype=object)
    cats = sorted({x for x in R.ravel()}, key=str)
    m = R.shape[1]
    counts = np.array([[np.sum(row == k) for k in cats] for row in R], dtype=np.float64)   # (n, K)
    p_j = counts.sum(0) / counts.sum()
    P_i = ((counts ** 2).sum(1) - m) / (m * (m - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else float("nan")


def cluster_resamples(clusters, n: int = 2000, seed: int = 0) -> list:
    """n index arrays, each resampling whole clusters with replacement (shared across score vectors)."""
    c = np.asarray(clusters)
    ids, inv = np.unique(c, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ids))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[k] for k in rng.integers(0, len(ids), size=len(ids))]) for _ in range(n)]


def auroc_columns(S, labels) -> np.ndarray:
    """AUROC of each column of S (n, K) against labels (ties 1/2) -> (K,)."""
    from scipy.stats import rankdata
    S = np.asarray(S, dtype=np.float64); y = np.asarray(labels).astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.full(S.shape[1], np.nan)
    r = rankdata(S, axis=0)
    return (r[y].sum(0) - npos * (npos + 1) / 2.0) / (npos * nneg)


def paired_auroc_bootstrap(S, labels, resamples, alpha: float = 0.05):
    """Point AUROC per column and the (B, K) resampled AUROC matrix on shared resamples."""
    y = np.asarray(labels)
    point = auroc_columns(S, y)
    B = np.stack([auroc_columns(np.asarray(S)[i], y[i]) for i in resamples])
    return point, B


def percentile_ci(vals, alpha: float = 0.05):
    v = np.asarray(vals, dtype=np.float64); v = v[~np.isnan(v)]
    if not len(v):
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# EXP-006: split-conformal threshold and alarm rates
# --------------------------------------------------------------------------

def conformal_threshold(neg_scores, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest calibration-negative score; +inf if that rank exceeds n.

    Alarm iff score > threshold. Marginal guarantee P(alarm | negative) <= alpha under exchangeability.
    """
    s = np.sort(np.asarray(neg_scores, dtype=np.float64))
    n = len(s); k = int(np.ceil((n + 1) * (1 - alpha) - 1e-12))
    return float("inf") if k > n or n == 0 else float(s[k - 1])


def group_conformal_threshold(neg_scores, groups, alpha: float) -> float:
    """Group-aware split conformal (EXP-007 A). Group score = max over that group's calibration negatives; threshold =
    the ceil((G+1)(1-alpha))-th smallest group score; +inf if that rank exceeds G (infeasible: no alarms).

    Alarm iff score > threshold. Guarantee: P(an item from a new exchangeable group is falsely alarmed) <= alpha,
    because that item's score is <= its group's max, and group maxima are exchangeable across groups.
    """
    s = np.asarray(neg_scores, dtype=np.float64); g = np.asarray(groups)
    gmax = np.array([s[g == k].max() for k in np.unique(g)]) if len(s) else np.array([])
    return conformal_threshold(gmax, alpha)


def rate_bootstrap(alarm, mask, resamples):
    """Point rate mean(alarm[mask]) and its values on shared resamples (index arrays). NaN where mask is empty."""
    a = np.asarray(alarm, dtype=np.float64); m = np.asarray(mask, dtype=bool)
    point = float(a[m].mean()) if m.any() else float("nan")
    B = np.array([a[i][m[i]].mean() if m[i].any() else np.nan for i in resamples])
    return point, B
