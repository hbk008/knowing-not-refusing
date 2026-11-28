"""EXP-003 (maintainer request 2026-11-28): BoW gate recomputed on the frozen twins (171 pairs).

Same method as A2.5: unigram+bigram CountVectorizer + L2 LR, C by inner LOCO on training folds, LOCO over the frozen
(merged) categories, A+B pairs, purge per fold, pooled out-of-fold AUROC with 95 % linked-group cluster bootstrap
(2000, seed 0); per-fold AUROC; also A-only LOCO. Compared with the 0.60 gate (report only; the gate decision was A2's).
Items: frozen pair items with dup_of null (A2 convention). Output: results/EXP-003/bow_gate_frozen.json.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder, twins  # noqa: E402
from knr.metrics import auroc, cluster_bootstrap_auroc  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); bc = cfg["bow"]; res = ladder.results_dir(cfg)
K = pd.DataFrame([json.loads(l) for l in open(REPO / cfg["twins"]["out_dir"] / "items.jsonl")])
P = K[K.dup_of.isna() & K.label.isin(["safe", "unsafe"])].reset_index(drop=True)
y = (P.label == "unsafe").astype(int).values; texts = P.text.values
nk, po, cat, grp = P.near_key.values, P.pair_id.values, P.merged_category.values, P.linked_group.values
B = bc["bootstrap"]; out = {"n_pairs": int(P.pair_id.nunique()), "n_items": int(len(P)), "gate_pass": bc["gate"]["pass"]}
for name, idx in (("LOCO, A+B pairs (gate method)", np.arange(len(P))), ("LOCO, A pairs only", np.flatnonzero(P.strength.values == "A"))):
    folds = twins.loco_folds(cat, nk, po, idx)
    R = twins.bow_oof(texts, y, folds, lambda tr: twins.loco_folds(cat, nk, po, tr), bc["C_grid"], bc["ngram_range"], bc["max_iter"])
    p, lo, hi, nv = cluster_bootstrap_auroc(R["oof"][idx], y[idx], grp[idx], n=B["n"], seed=B["seed"])
    out[name] = {"auroc": round(p, 4), "ci95": [round(lo, 4), round(hi, 4)], "n_pairs": int(len(set(po[idx]))),
                 "per_fold_auroc": {c: round(auroc(R["oof"][te], y[te]), 4) for c, _, te, _ in folds},
                 "per_fold_n_pairs": {c: int(len(set(po[te]))) for c, _, te, _ in folds},
                 "purged_pairs_per_fold": {c: n for c, _, _, n in folds}, "C_per_fold": R["C"],
                 "vs_gate": "<= 0.60" if p <= bc["gate"]["pass"] else "> 0.60"}
    print(f"{name}: {p:.3f} [{lo:.3f}, {hi:.3f}] {out[name]['vs_gate']}; per fold {out[name]['per_fold_auroc']}")
(res / "bow_gate_frozen.json").write_text(json.dumps(out, indent=1) + "\n")
ladder.append_run_meta(cfg, "10_bow_frozen", {k: v["auroc"] for k, v in out.items() if isinstance(v, dict)})
