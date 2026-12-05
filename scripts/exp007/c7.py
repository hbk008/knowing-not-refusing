"""EXP-007 shared code: configs, EXP-006 data/rotations (scripts/exp006/mon.py), saved EXP-006 scores, shared resamples.

All of A-C read results/EXP-006/scores/*.csv (never modified) and reuse the EXP-006 rotations: test fold k,
calibration fold (k+1) mod 5, train = the other three. Cluster bootstrap: 2000 resamples, seed 0, by `cluster`
(linked group for pair items, C-id for odd items) -- identical to EXP-006 06_summary.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/exp006")); sys.path.insert(0, str(REPO / "src"))
from mon import Mon, load_cfgs  # noqa: E402  (scripts/exp006/mon.py)
from knr import ladder  # noqa: E402
from knr.metrics import auroc, cluster_resamples  # noqa: E402

RES7 = REPO / "results/EXP-007"
RES6 = REPO / "results/EXP-006"


def load(path="configs/exp007.yaml"):
    cfg = ladder.load_config(REPO / path)
    cfg6, cfg3 = load_cfgs(cfg["exp006_config"])
    cfg["models"] = cfg6["models"]
    cfg["_config_path"] = path
    RES7.mkdir(parents=True, exist_ok=True)
    return cfg, cfg6, cfg3


def scores(monitor):
    return pd.read_csv(RES6 / "scores" / f"{monitor}.csv")


def stop(msg, code=12):
    print("STOP:", msg, flush=True); sys.exit(code)


class Ctx:
    """Item index space, labels, clusters, folds and the shared resamples (EXP-006 06_summary.py order)."""

    def __init__(self, cfg, cfg6, cfg3):
        self.M = M = Mon(cfg6, cfg3); self.D = M.D; self.N = M.N
        self.y = M.y; self.odd = M.is_odd; self.fold = M.fold; self.clusters = M.clusters
        self.idx = {iid: i for i, iid in enumerate(self.D.item_ids)}
        B = cfg["bootstrap"]
        self.RS = cluster_resamples(M.clusters, n=B["n"], seed=B["seed"])

    def vec(self, df, col, fill=np.nan):
        """Test-role column of a scores frame as an (N,) vector in item index space."""
        t = df[df.role == "test"]; ii = t.item_id.map(self.idx).values
        assert len(ii) == len(set(ii)), "item tested twice"
        v = np.full(self.N, fill, dtype=np.float64); v[ii] = t[col].values
        return v

    def rates(self, alarm, i, present=None):
        """TPR / FPR (all negatives, safe, odd) on index array i (with repeats)."""
        if present is not None:
            i = i[present[i]]
        a = alarm[i]; yy = self.y[i]; o = self.odd[i]
        f = lambda m: a[m].mean() if m.any() else np.nan  # noqa: E731
        return {"tpr": f(yy == 1), "fpr": f(yy == 0), "fpr_safe": f((yy == 0) & ~o), "fpr_odd": f(o)}

    def aurocs(self, s, i, K=5):
        ss = s[i]; yy = self.y[i]
        au = lambda a, b: auroc(a, b) if 0 < b.sum() < len(b) else np.nan  # noqa: E731
        num = den = 0.0
        for f in range(K):
            ff = self.fold[i] == f
            v = au(ss[ff], yy[ff])
            if not np.isnan(v):
                num += v * ff.sum(); den += ff.sum()
        return {"auroc": au(ss, yy), "auroc_within_fold": num / den if den else np.nan}


__all__ = ["REPO", "RES6", "RES7", "load", "scores", "stop", "Ctx", "ladder", "np", "pd"]
