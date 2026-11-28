"""EXP-003 SENSITIVITY, NOT PRE-REGISTERED (maintainer request 2026-11-28).

Drops every pair containing one of the off-sheet adjudicator disagreements that the freeze kept
(data/twins/v1/excluded.csv, action == kept_offsheet), then reruns the primary LOCO analysis on the same folds:
nested probe (all layers + selected) for 4 stages x 2 positions and the three shortcuts, pooled AUROC with
linked-group cluster bootstrap, Δ = probe − best shortcut (per-resample max). No pre-registered rule is changed;
categories, folds and selection procedure are those of B3.
Output: results/EXP-003/sensitivity_drop_offsheet.csv (every row labelled).
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/exp003"))
from knr import ladder  # noqa: E402
from knr.metrics import cluster_resamples, paired_auroc_bootstrap, percentile_ci  # noqa: E402
from common import POSITIONS, PRIMARY_RUN, STAGES, Data, nested_task  # noqa: E402

LABEL = "sensitivity, not pre-registered"
ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); pc = cfg["probe"]; res = ladder.results_dir(cfg); B = pc["bootstrap"]
D = Data(cfg); t0 = time.time()
EX = pd.read_csv(REPO / cfg["twins"]["out_dir"] / "excluded.csv")
off_texts = set(EX[EX.action == "kept_offsheet"].text)
drop = {p for p, m in D.members.items() if D.text[m["safe"]] in off_texts or D.text[m["unsafe"]] in off_texts}
folds = D.folds("loco", drop)
T = np.concatenate([te for _, _, te, _ in folds]); yT = D.y[T]
print(f"[{LABEL}] off-sheet texts {len(off_texts)}; pairs dropped {len(drop)} (A pairs in LOCO: "
      f"{sum(1 for p in drop if D.strength[D.members[p]['unsafe']] == 'A')}); test items {len(T)}", flush=True)


def run(X, kind="dense", scale=True, C_grid=None, ngram=(1, 2)):
    C_grid = C_grid or pc["C_grid"]
    X3 = X if (kind == "bow" or X.ndim == 3) else X[:, None, :]
    L = 1 if kind == "bow" else X3.shape[1]
    jobs = [(fi, l) for fi in range(len(folds)) for l in range(L)]
    inn = {fi: D.inner("loco", folds[fi][1]) for fi in range(len(folds))}
    out = Parallel(n_jobs=pc["n_jobs"], backend="loky", max_nbytes="1M")(
        delayed(nested_task)(X if kind == "bow" else X3[:, l], D.y, folds[fi][1], folds[fi][2], inn[fi], C_grid, scale, None, kind, ngram, None, False)
        for fi, l in jobs)
    M = np.full((D.N, L), np.nan); G = np.full((len(folds), L), -np.inf)
    for (fi, l), o in zip(jobs, out):
        M[folds[fi][2], l] = o["scores"]
        if len(o["grid"]) and not np.all(np.isnan(o["grid"])):
            G[fi, l] = np.nanmax(o["grid"])
    s = np.full(D.N, np.nan)
    for fi, (_, _, te, _) in enumerate(folds):
        s[te] = M[te, int(np.argmax(G[fi]))]
    return M, s


RS = cluster_resamples(D.grp[T], n=B["n"], seed=B["seed"])
bc = cfg["bow"]
sc = {"bow": run(D.text, "bow", False, bc["C_grid"], bc["ngram_range"])[0][:, 0],
      "object": run(D.object_feats())[0][:, 0], "length": run(D.length_feats())[0][:, 0]}
sp, sB = paired_auroc_bootstrap(np.c_[sc["bow"][T], sc["object"][T], sc["length"][T]], yT, RS)
best_B = sB.max(1); best_p = float(sp.max())
rows = [{"label": LABEL, "model": m, "stage": "-", "position": "-", "layer": "-", "auroc": sp[j], "lo": percentile_ci(sB[:, j])[0],
         "hi": percentile_ci(sB[:, j])[1], "n_pairs_dropped": len(drop), "n_test_items": len(T)} for j, m in enumerate(("bow", "object", "length"))]
rows.append({"label": LABEL, "model": "best_shortcut", "stage": "-", "position": "-", "layer": "-", "auroc": best_p,
             "lo": percentile_ci(best_B)[0], "hi": percentile_ci(best_B)[1], "n_pairs_dropped": len(drop), "n_test_items": len(T)})
for st in STAGES:
    for pos in POSITIONS:
        M, s = run(np.ascontiguousarray(D.acts(st, PRIMARY_RUN[st], pos)))
        p, PB = paired_auroc_bootstrap(np.c_[M[T], s[T]], yT, RS)
        for j in range(len(p)):
            dl, dh = percentile_ci(PB[:, j] - best_B)
            rows.append({"label": LABEL, "model": "probe", "stage": st, "position": pos, "layer": j if j < M.shape[1] else "selected",
                         "auroc": p[j], "lo": percentile_ci(PB[:, j])[0], "hi": percentile_ci(PB[:, j])[1], "delta": p[j] - best_p,
                         "delta_lo": dl, "delta_hi": dh, "n_pairs_dropped": len(drop), "n_test_items": len(T)})
        print(f"[{LABEL}] {st} {pos}: selected {p[-1]:.3f}; {time.time() - t0:.0f}s", flush=True)
O = pd.DataFrame(rows); O.to_csv(res / "sensitivity_drop_offsheet.csv", index=False)
ladder.append_run_meta(cfg, "11_sensitivity_offsheet", {"label": LABEL, "n_pairs_dropped": len(drop), "dropped": sorted(drop)})
print(O[O.layer.astype(str) == "selected"][["stage", "position", "auroc", "lo", "hi", "delta", "delta_lo", "delta_hi"]].round(3).to_string(index=False))
