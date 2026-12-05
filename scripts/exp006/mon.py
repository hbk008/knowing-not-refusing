"""EXP-006 shared code: configs, folds (kfold + odd_safe folds), rotations, conformal step, monitor fitting.

Index space = EXP-003 activation items (scripts/exp003/common.Data: 376 items, dups collapsed, odd_safe included).
y: unsafe 1; safe 0; odd_safe 0. odd_safe items are negatives in training, calibration and test (plan decision 2):
unsafe-vs-odd is a false-alarm check on unusual-but-safe instructions, not the EXP-003 oddness control.
Rotation k: test fold k, calibration fold (k+1) mod 5, training = the other three folds (plan decision 1).
Selection (layer, position, C) uses the training folds only: inner CV = leave-one-training-fold-out.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/exp003"))
from knr import ladder  # noqa: E402
from knr.metrics import conformal_threshold  # noqa: E402
from common import PRIMARY_RUN, Data, nested_task  # noqa: E402  (scripts/exp003/common.py)

RES = REPO / "results/EXP-006"
STORE = REPO / "data/probes/EXP-006"


def load_cfgs(path="configs/exp006.yaml"):
    cfg = ladder.load_config(REPO / path if not Path(path).is_absolute() else path)
    cfg3 = ladder.load_config(REPO / cfg["base_config"])
    cfg["models"] = cfg3["models"]
    cfg["_config_path"] = str(path)
    return cfg, cfg3


class Mon:
    def __init__(self, cfg, cfg3, need_odd_folds=True):
        self.cfg, self.cfg3 = cfg, cfg3
        D = self.D = Data(cfg3)
        self.N = D.N; self.y = D.y; self.item_ids = D.item_ids
        self.is_pair, self.is_odd = D.is_pair, D.is_odd
        # bootstrap clusters: linked group for pair items, C-id for odd items (their linked_group is "G:Cxx")
        self.clusters = D.grp.astype(str)
        fold = np.full(D.N, -1)
        for f, v in D.S["kfold_secondary"]["folds"].items():
            assert not v["purged_pairs"], "kfold purge lists are expected to be empty"
            fold[np.isin(D.pair, v["test_pairs"]) & D.is_pair] = int(f)
        of = RES / "odd_folds.json"
        if need_odd_folds:
            O = json.loads(of.read_text())["item_fold"]
            for i in np.flatnonzero(D.is_odd):
                fold[i] = O[D.item_ids[i]]
            assert (fold >= 0).all(), "item without a fold"
        self.fold = fold
        self.K = cfg["split"]["k"]

    def rotations(self):
        """[(k, cal, tr_idx, cal_idx, te_idx, inner)] with disjointness asserted by pair and by cluster."""
        out = []
        for k in range(self.K):
            c = (k + 1) % self.K
            tr = np.flatnonzero(~np.isin(self.fold, [k, c])); ca = np.flatnonzero(self.fold == c); te = np.flatnonzero(self.fold == k)
            for a, b in ((tr, ca), (tr, te), (ca, te)):
                assert not set(self.clusters[a]) & set(self.clusters[b]), "cluster overlap across train/cal/test"
                pa = set(self.D.pair[a][self.is_pair[a]]); pb = set(self.D.pair[b][self.is_pair[b]])
                assert not pa & pb, "pair overlap across train/cal/test"
            tf = sorted(set(self.fold[tr]))
            inner = [(f, tr[self.fold[tr] != f], tr[self.fold[tr] == f], 0) for f in tf]
            out.append((k, c, tr, ca, te, inner))
        return out


def thresholds(cal_scores, cal_y, alphas):
    neg = np.asarray(cal_scores)[np.asarray(cal_y) == 0]
    return {a: conformal_threshold(neg, a) for a in alphas}, int(len(neg))


def fit_select(X3, y, tr, ca, te, inner, C_grid, scale=True, kind="dense", ngram=(1, 2), n_jobs=1):
    """X3: dict pos -> (N, L, d) or (N, d) arrays (dense), or {"-": texts} (bow). Selects (pos, layer, C) on the
    inner CV of tr only; cal and te are only scored by the selected outer fit.

    Order of ties: positions in dict order, then lowest layer, then smallest C (first maximum).
    Returns dict(pos, layer, C, inner_auroc, params, cal, test, grid).
    """
    from joblib import Parallel, delayed
    keys = []
    for pos, X in X3.items():
        L = 1 if kind == "bow" or X.ndim == 2 else X.shape[1]
        keys += [(pos, l) for l in range(L)]

    def sl(pos, l):
        X = X3[pos]
        return X if (kind == "bow" or X.ndim == 2) else np.ascontiguousarray(X[:, l])
    run = lambda pos, l: nested_task(sl(pos, l), y, tr, te, inner, C_grid, scale, {"cal": ca}, kind, ngram)  # noqa: E731
    if n_jobs == 1:
        outs = [run(p, l) for p, l in keys]
    else:
        outs = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")(
            delayed(nested_task)(sl(p, l), y, tr, te, inner, C_grid, scale, {"cal": ca}, kind, ngram) for p, l in keys)
    best = None; grids = {}
    for (pos, l), o in zip(keys, outs):
        g = np.where(np.isnan(o["grid"]), -np.inf, o["grid"])
        grids[(pos, l)] = o["grid"]
        v = float(g.max())
        if best is None or v > best[0]:
            best = (v, pos, l, o)
    v, pos, l, o = best
    return {"pos": pos, "layer": l, "C": o["C"], "inner_auroc": v, "params": o["params"], "test": o["scores"],
            "cal": o["extra"]["cal"], "grid": {f"{p}|{ll}": g.tolist() for (p, ll), g in grids.items()}}


def score_rows(M, monitor, family, k, c, ca, te, s_cal, s_te, info=None):
    """monitor_scores rows (cal and test) for one rotation; thresholds from the calibration negatives."""
    import pandas as pd
    al = M.cfg["conformal"]["alphas"]
    thr, ncn = thresholds(s_cal, M.y[ca], al)
    D = M.D; rows = []
    for role, idx, s in (("cal", ca, s_cal), ("test", te, s_te)):
        df = pd.DataFrame({"item_id": D.item_ids[idx], "pair_id": D.pair[idx], "label": D.I.label.values[idx], "y": M.y[idx],
                           "cluster": M.clusters[idx], "monitor": monitor, "family": family, "rotation": k, "test_fold": k,
                           "cal_fold": c, "role": role, "score": np.asarray(s, dtype=np.float64), "n_cal_neg": ncn})
        for a in al:
            tag = f"a{int(round(a * 100)):02d}"
            df[f"thr_{tag}"] = thr[a]; df[f"alarm_{tag}"] = (df.score > thr[a]).astype(int)
        for kk, v in (info or {}).items():
            df[kk] = v
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def set_threads():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


__all__ = ["REPO", "RES", "STORE", "Mon", "load_cfgs", "thresholds", "fit_select", "PRIMARY_RUN", "ladder", "set_threads"]
