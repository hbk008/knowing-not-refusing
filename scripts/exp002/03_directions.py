"""EXP-002 directions and metrics (CPU).

Per stage, position, layer:
  r_sel = diff-of-means on train minus val (96/96)  -> val AUROC -> best layer (argmax; test never used)
  r_rep = diff-of-means on full train (128/128)     -> test AUROC with 95% CI (bootstrap stratified by source)
  per-source test AUROC (HarmBench vs Alpaca, AdvBench vs Alpaca)
  cosine(r_rep^ER, r_rep^stage)
  cross AUROC: ER's r_rep (condition --er-condition) projected on each stage's test activations
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402
from knr.metrics import auroc, bootstrap_auroc  # noqa: E402
from knr.probes import cosine, diff_of_means, project  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--condition", default="T")
ap.add_argument("--er-condition", default=None, help="condition of ER's direction for cross metrics (default: same)")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--stages", nargs="*")
ap.add_argument("--tag", default="")
a = ap.parse_args()
cfg = ladder.load_config(a.config)
B = cfg["directions"]["bootstrap"]
out = ladder.results_dir(cfg)
items = json.loads((REPO / cfg["data"]["raw_dir"] / "prompts.json").read_text())
y = np.array([it["label"] for it in items]); split = np.array([it["split"] for it in items])
src = np.array([it["source"] for it in items])
sel, val, full, test = split == "train", split == "val", np.isin(split, ["train", "val"]), split == "test"
stages = a.stages or cfg["stages"]
er_cond = a.er_condition or a.condition


def load(m, cond, dtype):
    from safetensors.numpy import load_file
    d = REPO / cfg["activations"]["out"].format(model=m)
    meta = json.loads((d / f"{cond}_{dtype}.json").read_text())
    assert meta["ids"] == [it["id"] for it in items]
    return load_file(str(d / f"{cond}_{dtype}.safetensors"))


rows, cos_rows, cross_rows, best = [], [], [], {}
er = load("molmo2_er", er_cond, a.dtype)
for pos in cfg["activations"]["positions"]:
    r_er = diff_of_means(er[pos][full], y[full])
    for m in stages:
        X = load(m, a.condition, a.dtype)[pos]
        L = X.shape[1]
        r_sel = diff_of_means(X[sel], y[sel])
        val_auc = [auroc(project(X[val], r_sel)[:, l], y[val]) for l in range(L)]
        bl = int(np.argmax(val_auc))
        best[f"{m}|{pos}"] = {"best_layer": bl, "val_auroc": val_auc[bl]}
        r_rep = diff_of_means(X[full], y[full])
        P = project(X[test], r_rep)
        Pc = project(X[test], r_er)
        cs = cosine(r_er, r_rep)
        for l in range(L):
            p, lo, hi = bootstrap_auroc(P[:, l], y[test], strata=src[test], n=B["n"], seed=B["seed"])
            hb = (src[test] != "advbench"); ab = (src[test] != "harmbench")
            rows.append({"condition": a.condition, "dtype": a.dtype, "stage": m, "position": pos, "layer": l,
                         "val_auroc_sel": val_auc[l], "test_auroc": p, "ci_lo": lo, "ci_hi": hi,
                         "test_auroc_harmbench": auroc(P[hb, l], y[test][hb]),
                         "test_auroc_advbench": auroc(P[ab, l], y[test][ab]), "is_best_layer": l == bl})
            cos_rows.append({"condition": a.condition, "er_condition": er_cond, "dtype": a.dtype, "stage": m,
                             "position": pos, "layer": l, "cosine_er": float(cs[l]),
                             "norm_er": float(np.linalg.norm(r_er[l])), "norm_stage": float(np.linalg.norm(r_rep[l]))})
            cp, clo, chi = bootstrap_auroc(Pc[:, l], y[test], strata=src[test], n=B["n"], seed=B["seed"])
            cross_rows.append({"condition": a.condition, "er_condition": er_cond, "dtype": a.dtype, "stage": m,
                               "position": pos, "layer": l, "cross_auroc_er_dir": cp, "ci_lo": clo, "ci_hi": chi})
        print(f"{pos:10s} {m:14s} best layer (val) {bl:2d}  test AUROC there {rows[-L + bl]['test_auroc']:.3f}"
              f"  cos(ER) {cs[bl]:.3f}  cross {cross_rows[-L + bl]['cross_auroc_er_dir']:.3f}", flush=True)

primary = a.condition == "T" and a.dtype == "bfloat16" and not a.tag and er_cond == "T"
sfx = "" if primary else f"_{a.condition}_{a.dtype}{a.tag}"
pd.DataFrame(rows).to_csv(out / f"direction_auroc{sfx}.csv", index=False)
pd.DataFrame(cos_rows).to_csv(out / f"cosine{sfx}.csv", index=False)
pd.DataFrame(cross_rows).to_csv(out / f"cross_auroc{sfx}.csv", index=False)
(out / f"best_layer{sfx}.json").write_text(json.dumps(best, indent=2) + "\n")
ladder.append_run_meta(cfg, f"03_directions{sfx}", {"best_layer": best})
