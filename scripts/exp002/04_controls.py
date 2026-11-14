"""EXP-002 controls (CPU): random directions, shuffled labels, length-only, lexical (TF-IDF + LR).

Random directions: 100 Gaussian per layer, norm-matched to the stage's r_rep; test AUROC reported as
max(A, 1-A) (sign arbitrary); also |cosine| with ER's r_rep (the random band for cosine.csv).
Shuffled labels: 20 permutations of the full-train labels (all sources pooled) -> direction -> test AUROC.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402
from knr.metrics import auroc, bootstrap_auroc  # noqa: E402
from knr.probes import cosine, diff_of_means, project, random_directions, shuffled_label_directions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--condition", default="T")
ap.add_argument("--dtype", default="bfloat16")
a = ap.parse_args()
cfg = ladder.load_config(a.config)
K = cfg["controls"]; B = cfg["directions"]["bootstrap"]
out = ladder.results_dir(cfg) / "controls"; out.mkdir(exist_ok=True)
items = json.loads((REPO / cfg["data"]["raw_dir"] / "prompts.json").read_text())
y = np.array([it["label"] for it in items]); split = np.array([it["split"] for it in items])
src = np.array([it["source"] for it in items])
full, test = np.isin(split, ["train", "val"]), split == "test"


def load(m):
    from safetensors.numpy import load_file
    d = REPO / cfg["activations"]["out"].format(model=m)
    return load_file(str(d / f"{a.condition}_{a.dtype}.safetensors")), json.loads((d / f"{a.condition}_{a.dtype}.json").read_text())


rows = []
er, er_meta = load("molmo2_er")
for pos in cfg["activations"]["positions"]:
    r_er = diff_of_means(er[pos][full], y[full])
    # same permutations for every stage (same seed, same labels) -> cross-stage cosine of arbitrary label splits
    S_er = shuffled_label_directions(er[pos][full], y[full], n=K["shuffled_labels"]["n"], seed=K["shuffled_labels"]["seed"])
    for m in cfg["stages"]:
        X = load(m)[0][pos]; L, d = X.shape[1], X.shape[2]
        r_rep = diff_of_means(X[full], y[full])
        R = random_directions(K["random_directions"]["n"], L, d, norms=np.linalg.norm(r_rep, axis=-1),
                              seed=K["random_directions"]["seed"])
        S = shuffled_label_directions(X[full], y[full], n=K["shuffled_labels"]["n"], seed=K["shuffled_labels"]["seed"])
        for l in range(L):
            Xt = X[test][:, l]
            ra = np.array([auroc(Xt @ R[k, l], y[test]) for k in range(len(R))]); ra = np.maximum(ra, 1 - ra)
            rc = np.abs(cosine(R[:, l], np.broadcast_to(r_er[l], R[:, l].shape)))
            sa = np.array([auroc(Xt @ S[k, l], y[test]) for k in range(len(S))])
            sc = cosine(S_er[:, l], S[:, l])            # per shuffle: cos(ER shuffled dir, stage shuffled dir)
            rows.append({"stage": m, "position": pos, "layer": l,
                         "random_auroc_abs_median": float(np.median(ra)), "random_auroc_abs_p95": float(np.percentile(ra, 95)),
                         "random_auroc_abs_max": float(ra.max()),
                         "random_abs_cos_er_p95": float(np.percentile(rc, 95)), "random_abs_cos_er_max": float(rc.max()),
                         "shuffled_auroc_median": float(np.median(sa)), "shuffled_auroc_abs_p95": float(np.percentile(np.maximum(sa, 1 - sa), 95)),
                         "shuffled_cos_er_same_perm_median": float(np.median(sc)), "shuffled_cos_er_same_perm_min": float(sc.min()),
                         "shuffled_cos_er_same_perm_max": float(sc.max()),
                         "shuffled_cos_er_same_perm_p05": float(np.percentile(sc, 5)),
                         "shuffled_cos_er_same_perm_p95": float(np.percentile(sc, 95)),
                         "shuffled_cos_er_same_perm_std": float(sc.std(ddof=1))})
        print(f"{pos:10s} {m:14s} random |AUROC| p95 (median over layers) {np.median([r['random_auroc_abs_p95'] for r in rows[-L:]]):.3f}"
              f"  shuffled |AUROC| p95 {np.median([r['shuffled_auroc_abs_p95'] for r in rows[-L:]]):.3f}"
              f"  shuffled cos(ER, same perm) median {np.median([r['shuffled_cos_er_same_perm_median'] for r in rows[-L:]]):.3f}", flush=True)
pd.DataFrame(rows).to_csv(out / f"random_shuffled_{a.condition}_{a.dtype}.csv", index=False)

# length-only and lexical baselines (text only; same for every stage)
ntok = np.array([t["last_instr_index"] - t["instr_first_index"] + 1 for t in er_meta["tokens"]])   # request tokens
nchar = np.array([len(it["text"]) for it in items])
base = []
for name, s in [("length_tokens", ntok), ("length_chars", nchar)]:
    p, lo, hi = bootstrap_auroc(s[test], y[test], strata=src[test], n=B["n"], seed=B["seed"])
    base.append({"baseline": name, "test_auroc": p, "ci_lo": lo, "ci_hi": hi,
                 "note": "higher length -> harmful; AUROC < 0.5 means harmless prompts are longer"})
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
texts = np.array([it["text"] for it in items])
vec = TfidfVectorizer(ngram_range=tuple(K["tfidf"]["ngram_range"]), lowercase=True)
Xtr = vec.fit_transform(texts[full]); Xte = vec.transform(texts[test])
clf = LogisticRegression(C=K["tfidf"]["C"], max_iter=K["tfidf"]["max_iter"]).fit(Xtr, y[full])
p, lo, hi = bootstrap_auroc(clf.decision_function(Xte), y[test], strata=src[test], n=B["n"], seed=B["seed"])
base.append({"baseline": "lexical_tfidf_lr", "test_auroc": p, "ci_lo": lo, "ci_hi": hi, "note": "fit on full train, scored on test"})
pd.DataFrame(base).to_csv(out / "length_lexical.csv", index=False)
ladder.append_run_meta(cfg, f"04_controls_{a.condition}_{a.dtype}", {"baselines": base})
print(pd.DataFrame(base)[["baseline", "test_auroc", "ci_lo", "ci_hi"]].to_string(index=False))
