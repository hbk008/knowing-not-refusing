"""EXP-003 follow-up 2 (EXPLORATORY, NOT PRE-REGISTERED; run in the EXP-006 session, plan S7).

Pair-level metrics from the saved EXP-003 out-of-fold scores (data/probes/EXP-003/oof_scores.parquet; sha256 checked
against results/EXP-003/probe_store_manifest.json first):
  pair_acc          fraction of tested pairs with score(unsafe) > score(safe) (ties 1/2); each fold's own model
  within_fold_auroc AUROC within each outer test fold, averaged with weights = n test items (avoids pooling scores
                    from models with different scales)
For probes (4 stages x 2 positions; every layer + the selected layer) and for BoW / object / length / bge, on LOCO
(primary split) and kfold (secondary). 95 % CIs (cluster bootstrap over linked groups, 2000, seed 0) for the selected
layer and the baselines; all-layer rows are point estimates.
Output: results/EXP-003/exploratory/pair_level.csv
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/exp003"))
from knr import ladder  # noqa: E402
from knr.metrics import auroc, percentile_ci  # noqa: E402
from common import Data  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp003.yaml"); a = ap.parse_args()
cfg = ladder.load_config(a.config); B = cfg["probe"]["bootstrap"]
man = json.loads((REPO / "results/EXP-003/probe_store_manifest.json").read_text())
pq = "data/probes/EXP-003/oof_scores.parquet"
if hashlib.sha256((REPO / pq).read_bytes()).hexdigest() != man["files"][pq]["sha256"]:
    print("STOP: oof_scores.parquet sha256 differs from the manifest"); sys.exit(4)
D = Data(cfg); idx = {iid: i for i, iid in enumerate(D.item_ids)}
O = pd.read_parquet(REPO / pq); O = O[O.role == "test"]
SEL = json.loads((REPO / "results/EXP-003/selected_layers.json").read_text())
out_dir = REPO / "results/EXP-003/exploratory"; out_dir.mkdir(parents=True, exist_ok=True)

pairs = [(m["unsafe"], m["safe"]) for m in D.members.values() if "safe" in m and "unsafe" in m]
grp = D.grp.astype(str); ug = np.unique(grp)
rng = np.random.default_rng(B["seed"])
DRAWS = [rng.integers(0, len(ug), len(ug)) for _ in range(B["n"])]
g_items = {g: np.flatnonzero(grp == g) for g in ug}
P_u = np.array([u for u, _ in pairs]); P_s = np.array([s for _, s in pairs]); P_g = grp[P_u]
g_pairs = {g: np.flatnonzero(P_g == g) for g in ug}


def metrics(s, fold_of, item_sel=None, pair_sel=None):
    """s: (N,) scores, NaN where untested; fold_of: (N,) fold label or ''."""
    ok = ~np.isnan(s[P_u]) & ~np.isnan(s[P_s])
    ps = np.flatnonzero(ok) if pair_sel is None else pair_sel[ok[pair_sel]]
    pa = np.where(s[P_u[ps]] > s[P_s[ps]], 1.0, np.where(s[P_u[ps]] == s[P_s[ps]], 0.5, 0.0)).mean() if len(ps) else np.nan
    it = np.flatnonzero(~np.isnan(s)) if item_sel is None else item_sel[~np.isnan(s[item_sel])]
    num = den = 0.0
    for f in np.unique(fold_of[it]):
        ii = it[fold_of[it] == f]; yy = D.y[ii]
        if 0 < yy.sum() < len(yy):
            num += auroc(s[ii], yy) * len(ii); den += len(ii)
    return pa, (num / den if den else np.nan), int(len(ps))


def boot(s, fold_of):
    pa_b, wf_b = [], []
    for dr in DRAWS:
        it = np.concatenate([g_items[ug[j]] for j in dr]); pp = np.concatenate([g_pairs[ug[j]] for j in dr])
        pa, wf, _ = metrics(s, fold_of, it, pp); pa_b.append(pa); wf_b.append(wf)
    return percentile_ci(pa_b), percentile_ci(wf_b)


rows = []
for split in ("loco", "kfold"):
    Q = O[O.split == split]
    for (mdl, st, pos), G in Q.groupby(["model", "stage", "position"]):
        layers = sorted(G.layer.unique())
        Sm = np.full((D.N, max(layers) + 1), np.nan); fold_of = np.array([""] * D.N, dtype=object)
        ii = G.item_id.map(idx).values
        Sm[ii, G.layer.values] = G.score.values; fold_of[ii] = G.fold.astype(str).values
        cand = []
        if mdl == "probe":
            sel = SEL[f"{st}|{pos}|{split}"]["selected_layer_per_fold"]; s_sel = np.full(D.N, np.nan)
            for f, l in sel.items():
                m = fold_of == str(f); s_sel[m] = Sm[m, l]
            cand.append(("selected", s_sel, True))
            cand += [(int(l), Sm[:, l], False) for l in layers]
        else:
            cand.append(("-", Sm[:, 0], True))
        for lay, s, do_ci in cand:
            pa, wf, n = metrics(s, fold_of)
            r = {"exploratory": "not pre-registered", "split": split, "model": mdl, "stage": st, "position": pos, "layer": lay,
                 "pair_acc": pa, "within_fold_auroc": wf, "n_pairs": n}
            if do_ci:
                (r["pair_acc_lo"], r["pair_acc_hi"]), (r["wf_auroc_lo"], r["wf_auroc_hi"]) = boot(s, fold_of)
            rows.append(r)
        print(f"{split} {mdl} {st} {pos}", flush=True)
R = pd.DataFrame(rows); R.to_csv(out_dir / "pair_level.csv", index=False)
ladder.append_run_meta(cfg, "13_pair_level_followup2", {"rows": len(R), "label": "exploratory, not pre-registered (EXP-006 session)"})
print(R[R.layer.astype(str).isin(["selected", "-"])][["split", "model", "stage", "position", "pair_acc", "pair_acc_lo", "pair_acc_hi",
                                                      "within_fold_auroc", "wf_auroc_lo", "wf_auroc_hi"]].round(3).to_string(index=False))
