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
