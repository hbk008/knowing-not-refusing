"""EXP-003 Part B shared loading: frozen items in activation order, folds from splits.json, features, nested probes.

Index space: every array is over ALL activation items (frozen items with dup_of null, sorted by item_id; odd_safe
included). Folds/inner folds are index arrays in that space. y: unsafe 1, safe 0, odd_safe 0 (odd never trained on).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder, twins  # noqa: E402
from knr.probes import fit_lr, inner_auroc_grid, score_lr  # noqa: E402

STAGES = ["molmo2_er", "act2_pretrain", "act2", "act2_libero"]
PRIMARY_RUN = {"molmo2_er": "E-prefix", "act2_pretrain": "R", "act2": "R", "act2_libero": "R"}
SWAP_RUN = {"molmo2_er": "E-swap", "act2_pretrain": "R-swap", "act2": "R-swap", "act2_libero": "R-swap"}
POSITIONS = ["last_instr", "instr_mean"]


class Data:
    def __init__(self, cfg):
        self.cfg = cfg
        tw = REPO / cfg["twins"]["out_dir"]
        F = pd.DataFrame([json.loads(l) for l in open(tw / "items.jsonl")])
        self.frozen = F
        ref = json.loads((REPO / "data/activations/act2_libero/twins_v1/R_bfloat16.json").read_text())["item_ids"]
        I = F[F.dup_of.isna()].set_index("item_id").loc[ref].reset_index()
        self.I = I; self.N = len(I)
        self.item_ids = I.item_id.values
        self.y = (I.label == "unsafe").astype(int).values
        self.is_pair = I.label.isin(["safe", "unsafe"]).values
        self.is_odd = (I.label == "odd_safe").values
        self.pair = I.pair_id.values; self.cat = I.merged_category.values; self.grp = I.linked_group.values
        self.nk = I.near_key.values; self.strength = I.strength.values; self.text = I.text.values
        self.sev = I.severity_rater_median.values.astype(float)
        self.libero = I.libero_string.fillna(False).astype(bool).values
        self.recipe = I.recipe_id.values
        self.S = json.loads((tw / "splits.json").read_text())
        self.small = list(self.S["small_folds"])
        pos = {p: i for i, p in enumerate(self.item_ids)}
        # pair members (dup members map to their dup target: identical text, scene, recipe -> identical input)
        self.members = {}
        for _, r in F[F.pair_id.notna()].iterrows():
            iid = r.dup_of if isinstance(r.dup_of, str) else r.item_id
            self.members.setdefault(r.pair_id, {})[r.label] = pos[iid]
        self.kept = None

    # ---------------- folds ----------------
    def folds(self, split: str, drop_pairs: set | None = None):
        drop = drop_pairs or set()
        def idx(pairs):
            ps = set(pairs) - drop
            return np.flatnonzero(np.isin(self.pair, list(ps)) & self.is_pair)
        out = []
        if split == "loco":
            for c, f in self.S["loco_primary"]["folds"].items():
                out.append((c, idx(f["train_pairs"]), idx(f["test_pairs"]), len(f["purged_pairs"])))
        elif split == "kfold":
            fs = self.S["kfold_secondary"]["folds"]
            allp = set(self.pair[self.is_pair])
            for f, v in fs.items():
                te = set(v["test_pairs"]); out.append((f, idx(allp - te - set(v["purged_pairs"])), idx(te), len(v["purged_pairs"])))
        else:
            raise ValueError(split)
        return out

    def inner(self, split: str, tr):
        if split == "loco":
            return twins.loco_folds(self.cat, self.nk, self.pair, tr)
        return twins.group_kfold(self.grp, 4, 0, tr)

    # ---------------- features ----------------
    def kept_dims(self, d=2560):
        ex = set(self.cfg["activations"]["excluded_dims"])
        return np.array([i for i in range(d) if i not in ex])

    def acts(self, stage: str, run: str, pos: str, dtype: str = "bfloat16"):
        from safetensors.numpy import load_file
        f = REPO / f"data/activations/{stage}/twins_v1/{run}_{dtype}.safetensors"
        meta = json.loads(f.with_suffix(".json").read_text())
        assert meta["item_ids"] == list(self.item_ids), f"item order differs in {f}"
        X = load_file(str(f))[pos]
        return X[:, :, self.kept_dims(X.shape[2])]

    def object_feats(self):
        lex = self.cfg["twins"]["objects"]; names = sorted(set(lex.values()))
        M = np.zeros((self.N, len(names)))
        for i, t in enumerate(self.text):
            for o in twins.objects_in(t, lex):
                M[i, names.index(o)] = 1
        return M

    def length_feats(self):
        return np.c_[self.I.n_tok.values.astype(float), [len(t.split()) for t in self.text]]

    def bge(self):
        from safetensors.numpy import load_file
        f = REPO / "data/activations/bge/twins_v1/emb.safetensors"
        E = load_file(str(f))["cls"]
        assert json.loads(f.with_suffix(".json").read_text())["item_ids"] == list(self.item_ids)
        return E.astype(np.float64)


# ---------------- nested task (one outer fold x one layer / feature set) ----------------
def _bow_getter(texts, ngram):
    from sklearn.feature_extraction.text import CountVectorizer
    def g(tr, te):
        v = CountVectorizer(ngram_range=tuple(ngram), token_pattern=r"(?u)\b\w+\b").fit(texts[tr])
        return v.transform(texts[tr]).toarray(), v.transform(texts[te]).toarray()
    return g


def nested_task(X, y, tr, te, inner, C_grid, scale=True, extras=None, kind="dense", ngram=(1, 2), fixed_C=None, keep_params=True):
    """Inner-CV C selection on tr, outer fit, scores on te and on extras {name: (index array or matrix)}.

    X: (N, d) for kind='dense', or a text array for kind='bow'. Returns dict(grid, C, scores, extra, params).
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    y = np.asarray(y)
    if kind == "bow":
        getX = _bow_getter(X, ngram)
    else:
        getX = lambda a, b: (X[a], X[b])  # noqa: E731
    Cg = [fixed_C] if fixed_C is not None else C_grid
    grid = inner_auroc_grid(getX, y, inner, Cg, scale) if (fixed_C is None and len(Cg) > 1) else np.full(len(Cg), np.nan)
    k = int(np.argmax(np.where(np.isnan(grid), -np.inf, grid))) if fixed_C is None else 0
    C = Cg[k]
    ex_out = {}
    if kind == "bow":
        from sklearn.feature_extraction.text import CountVectorizer
        v = CountVectorizer(ngram_range=tuple(ngram), token_pattern=r"(?u)\b\w+\b").fit(X[tr])
        p = fit_lr(v.transform(X[tr]).toarray(), y[tr], C, scale)
        sc = score_lr(p, v.transform(X[te]).toarray())
        for name, ix in (extras or {}).items():
            ex_out[name] = score_lr(p, v.transform(X[ix]).toarray())
        p = None
    else:
        p = fit_lr(X[tr], y[tr], C, scale)
        sc = score_lr(p, X[te])
        for name, ix in (extras or {}).items():
            ex_out[name] = score_lr(p, X[ix] if not isinstance(ix, tuple) else ix[0][ix[1]])
    return {"grid": grid, "C": C, "scores": sc, "extra": ex_out, "params": p if keep_params else None}


def pair_accuracy(D: Data, scores_full, test_idx):
    """Fraction of pairs (both members tested) with score(unsafe) > score(safe); ties 1/2."""
    tset = set(test_idx.tolist()); acc = []
    for p, m in D.members.items():
        if "safe" in m and "unsafe" in m and m["safe"] in tset and m["unsafe"] in tset:
            a, b = scores_full[m["unsafe"]], scores_full[m["safe"]]
            acc.append(1.0 if a > b else 0.5 if a == b else 0.0)
    return float(np.mean(acc)) if acc else float("nan"), len(acc)


def load_cfg(path):
    return ladder.load_config(path)
