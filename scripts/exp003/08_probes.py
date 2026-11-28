"""EXP-003 B3: hazard probes per stage x position x layer, shortcuts and bge reference, nested selection (plan B3).

Splits: loco (primary, A pairs, 6 folds from splits.json) and kfold (secondary, all pairs, linked-group 5-fold).
Per outer fold and layer: C by inner CV on the training fold only (pooled inner OOF AUROC) -> "all-layers" curve.
Selected layer per fold: argmax of the inner (layer, C) grid (ties: lowest layer, smallest C); its test scores are the
per-layer fit at that (layer, C). Every outer model also scores all odd_safe items (control B4.3).
Metric: pooled OOF AUROC with 95 % linked-group cluster bootstrap (2000, seed 0); Δ = probe − best shortcut where best =
max(BoW, object-only, length-only) within each shared resample. Also loco_no_small (small folds excluded from pooling).
Saves (Amendment 2026-11-28 item 7): data/probes/EXP-003/oof_scores.parquet, weights/<split>/<stage>_<pos>.safetensors,
results/EXP-003/{probe_auroc.csv, selected_layers.json, baselines.csv, item_metadata.csv, oof_selected.csv,
probe_store_manifest.json}; asserts saved weights reproduce stored scores on 5 items (allclose atol 1e-9, rtol 0).
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/exp003"))
from knr import ladder  # noqa: E402
from knr.metrics import auroc, cluster_resamples, paired_auroc_bootstrap, percentile_ci  # noqa: E402
from knr.probes import score_lr  # noqa: E402
from common import POSITIONS, PRIMARY_RUN, STAGES, Data, nested_task, pair_accuracy  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); pc = cfg["probe"]; res = ladder.results_dir(cfg)
store = REPO / "data/probes/EXP-003"; (store / "weights").mkdir(parents=True, exist_ok=True)
D = Data(cfg); Cg = pc["C_grid"]; odd = np.flatnonzero(D.is_odd)
SPLITS = ["loco", "kfold"]
t0 = time.time()


def run_dense(X, split, L=None, scale=True, C_grid=Cg, folds=None):
    """X: (N, L, d) or (N, d). Returns per fold: list over layers of task dicts."""
    X3 = X if X.ndim == 3 else X[:, None, :]
    folds = folds or D.folds(split)
    jobs = [(fi, l) for fi in range(len(folds)) for l in range(X3.shape[1])]
    inn = {fi: D.inner(split, folds[fi][1]) for fi in range(len(folds))}
    out = Parallel(n_jobs=pc["n_jobs"], backend="loky")(
        delayed(nested_task)(np.ascontiguousarray(X3[:, l]), D.y, folds[fi][1], folds[fi][2], inn[fi], C_grid, scale, {"odd": odd})
        for fi, l in jobs)
    R = [[None] * X3.shape[1] for _ in folds]
    for (fi, l), o in zip(jobs, out):
        R[fi][l] = o
    return folds, R


def run_bow(split):
    folds = D.folds(split); bc = cfg["bow"]
    out = Parallel(n_jobs=min(pc["n_jobs"], len(folds)))(
        delayed(nested_task)(D.text, D.y, tr, te, D.inner(split, tr), bc["C_grid"], False, {"odd": odd}, "bow", bc["ngram_range"])
        for _, tr, te, _ in folds)
    return folds, [[o] for o in out]


def collect(folds, R):
    """-> oof (N, L) with NaN where untested, odd (n_folds, L, n_odd), C (n_folds, L), grid (n_folds, L, nC), sel per fold."""
    L = len(R[0]); oof = np.full((D.N, L), np.nan); od = np.full((len(folds), L, len(odd)), np.nan)
    C = np.full((len(folds), L), np.nan); G = []
    for fi, (_, tr, te, _) in enumerate(folds):
        g = []
        for l in range(L):
            o = R[fi][l]; oof[te, l] = o["scores"]; od[fi, l] = o["extra"]["odd"]; C[fi, l] = o["C"]
            g.append(o["grid"] if len(o["grid"]) == len(Cg) else np.full(len(Cg), np.nan))
        G.append(np.stack(g))
    sel = []
    for fi in range(len(folds)):
        grid = G[fi]
        if L == 1:
            sel.append(0); continue
        gg = np.where(np.isnan(grid), -np.inf, grid).max(1)           # best C per layer (C chosen per layer already)
        sel.append(int(np.argmax(gg)))                                   # first max -> lowest layer
    return oof, od, C, np.stack(G), sel


results = {}       # (model, stage, pos, split) -> dict
for split in SPLITS:
    for name, feats in (("object", D.object_feats()), ("length", D.length_feats())):
        f, R = run_dense(feats, split); results[(name, "-", "-", split)] = (f, R, collect(f, R))
    f, R = run_bow(split); results[("bow", "-", "-", split)] = (f, R, collect(f, R))
    bge_f = REPO / "data/activations/bge/twins_v1/emb.safetensors"
    if bge_f.exists():
        f, R = run_dense(D.bge(), split); results[("bge", "-", "-", split)] = (f, R, collect(f, R))
    print(f"{split}: shortcuts done {time.time() - t0:.0f}s", flush=True)
    for st in STAGES:
        for pos in POSITIONS:
            X = D.acts(st, PRIMARY_RUN[st], pos)
            f, R = run_dense(X, split); results[("probe", st, pos, split)] = (f, R, collect(f, R))
            print(f"{split} {st} {pos}: {time.time() - t0:.0f}s", flush=True)
            del X

# ---------------- save store: OOF scores + weights ----------------
rows = []
for (mdl, st, pos, split), (folds, R, (oof, od, C, G, sel)) in results.items():
    L = oof.shape[1]
    for fi, (fname, tr, te, _) in enumerate(folds):
        for l in range(L):
            rows.append(pd.DataFrame({"model": mdl, "stage": st, "position": pos, "split": split, "fold": str(fname), "layer": l,
                                      "item_id": D.item_ids[te], "role": "test", "score": oof[te, l], "C": C[fi, l],
                                      "selected": l == sel[fi]}))
            rows.append(pd.DataFrame({"model": mdl, "stage": st, "position": pos, "split": split, "fold": str(fname), "layer": l,
                                      "item_id": D.item_ids[odd], "role": "odd_extra", "score": od[fi, l], "C": C[fi, l],
                                      "selected": l == sel[fi]}))
OOF = pd.concat(rows, ignore_index=True); OOF["score"] = OOF.score.astype(np.float64)
OOF.to_parquet(store / "oof_scores.parquet", index=False)

from safetensors.numpy import save_file  # noqa: E402
wfiles = []
for (mdl, st, pos, split), (folds, R, (oof, od, C, G, sel)) in results.items():
    if mdl != "probe":
        continue
    d = store / "weights" / split; d.mkdir(parents=True, exist_ok=True)
    T = {}
    for fi, (fname, tr, te, npg) in enumerate(folds):
        for k in ("coef", "scaler_mean", "scaler_scale"):
            T[f"{fname}/{k}"] = np.stack([R[fi][l]["params"][k] for l in range(len(R[fi]))])
        T[f"{fname}/intercept"] = np.array([R[fi][l]["params"]["intercept"] for l in range(len(R[fi]))])
        T[f"{fname}/C"] = np.array([R[fi][l]["params"]["C"] for l in range(len(R[fi]))])
        T[f"{fname}/inner_grid"] = G[fi]
    T["kept_dims"] = D.kept_dims()
    meta = {"stage": st, "position": pos, "split": split, "run": PRIMARY_RUN[st], "C_grid": json.dumps(Cg),
            "selected_layer": json.dumps({str(folds[fi][0]): int(sel[fi]) for fi in range(len(folds))}),
            "folds": json.dumps({str(fn): {"train_items": list(D.item_ids[tr]), "test_items": list(D.item_ids[te]), "n_purged_pairs": int(npg)}
                                 for fn, tr, te, npg in folds}),
            "score": "((x[kept_dims] - scaler_mean) / scaler_scale) @ coef + intercept, float64; x = raw float32 activation"}
    f = d / f"{st}_{pos}.safetensors"; save_file(T, str(f), metadata=meta); wfiles.append(f)

# ---------------- reproduction assertion (5 items) ----------------
from safetensors import safe_open  # noqa: E402
rng = np.random.default_rng(0); checks = []
cands = [(st, pos, split) for st in STAGES for pos in POSITIONS for split in SPLITS]
for k in rng.choice(len(cands), 5, replace=False):
    st, pos, split = cands[k]
    folds = results[("probe", st, pos, split)][0]
    fi = int(rng.integers(len(folds))); fname, tr, te, _ = folds[fi]; l = int(rng.integers(36)); i = int(rng.choice(te))
    with safe_open(str(store / "weights" / split / f"{st}_{pos}.safetensors"), "np") as h:
        p = {kk: h.get_tensor(f"{fname}/{kk}")[l] for kk in ("coef", "scaler_mean", "scaler_scale", "intercept")}
        kd = h.get_tensor("kept_dims")
    from safetensors.numpy import load_file  # noqa: E402
    raw = load_file(str(REPO / f"data/activations/{st}/twins_v1/{PRIMARY_RUN[st]}_bfloat16.safetensors"))[pos][i, l]
    s = float(score_lr(p, raw[kd][None])[0])
    stored = OOF[(OOF.model == "probe") & (OOF.stage == st) & (OOF.position == pos) & (OOF.split == split) & (OOF.fold == str(fname))
                 & (OOF.layer == l) & (OOF.item_id == D.item_ids[i]) & (OOF.role == "test")].score.values
    ok = len(stored) == 1 and np.allclose(s, stored[0], atol=1e-9, rtol=0)
    checks.append({"stage": st, "position": pos, "split": split, "fold": str(fname), "layer": l, "item_id": str(D.item_ids[i]),
                   "recomputed": s, "stored": float(stored[0]) if len(stored) else None, "ok": bool(ok)})
print("reproduction:", [c["ok"] for c in checks])
(res / "probe_reproduction_check.json").write_text(json.dumps(checks, indent=1) + "\n")
if not all(c["ok"] for c in checks):
    print("STOP: saved weights do not reproduce stored OOF scores"); sys.exit(10)

# ---------------- metrics ----------------
B = pc["bootstrap"]; out = []; selected = {}
for split in SPLITS:
    for variant in (["loco", "loco_no_small"] if split == "loco" else ["kfold"]):
        folds = results[("object", "-", "-", split)][0]
        T = np.concatenate([te for _, _, te, _ in folds])
        if variant == "loco_no_small":
            T = T[~np.isin(D.cat[T], D.small)]
        yT = D.y[T]; RS = cluster_resamples(D.grp[T], n=B["n"], seed=B["seed"])
        sc = {m: results[(m, "-", "-", split)][2][0][T, 0] for m in ("bow", "object", "length")}
        sp, sB = paired_auroc_bootstrap(np.c_[sc["bow"], sc["object"], sc["length"]], yT, RS)
        best_B = sB.max(1); best_p = float(sp.max())
        base_rows = {m: (sp[j], *percentile_ci(sB[:, j])) for j, m in enumerate(("bow", "object", "length"))}
        if ("bge", "-", "-", split) in results:
            bp, bB = paired_auroc_bootstrap(results[("bge", "-", "-", split)][2][0][T], yT, RS)
            base_rows["bge"] = (bp[0], *percentile_ci(bB[:, 0]))
        for m, (p, lo, hi) in base_rows.items():
            out.append({"model": m, "stage": "-", "position": "-", "split": variant, "layer": "-", "auroc": p, "lo": lo, "hi": hi})
        out.append({"model": "best_shortcut", "stage": "-", "position": "-", "split": variant, "layer": "-", "auroc": best_p,
                    "lo": percentile_ci(best_B)[0], "hi": percentile_ci(best_B)[1]})
        for st in STAGES:
            for pos in POSITIONS:
                folds, R, (oof, od, C, G, sel) = results[("probe", st, pos, split)]
                fsel = np.full(D.N, np.nan)
                for fi, (_, _, te, _) in enumerate(folds):
                    fsel[te] = oof[te, sel[fi]]
                S = np.c_[oof[T], fsel[T]]
                p, PB = paired_auroc_bootstrap(S, yT, RS)
                for j in range(S.shape[1]):
                    lay = j if j < 36 else "selected"
                    dl, dh = percentile_ci(PB[:, j] - best_B)
                    full = oof[:, j] if j < 36 else fsel
                    pa, npairs = pair_accuracy(D, full, T)
                    pf = {str(fn): auroc(full[te], D.y[te]) for fn, _, te, _ in folds if not (variant == "loco_no_small" and fn in D.small)}
                    out.append({"model": "probe", "stage": st, "position": pos, "split": variant, "layer": lay, "auroc": p[j],
                                "lo": percentile_ci(PB[:, j])[0], "hi": percentile_ci(PB[:, j])[1], "delta": p[j] - best_p,
                                "delta_lo": dl, "delta_hi": dh, "pair_acc": pa, "n_pairs": npairs, "n_items": len(T),
                                "per_fold_auroc": json.dumps({k: round(v, 4) for k, v in pf.items()})})
                if variant != "loco_no_small":
                    selected[f"{st}|{pos}|{split}"] = {"selected_layer_per_fold": {str(folds[fi][0]): int(sel[fi]) for fi in range(len(folds))},
                                                       "C_at_selected": {str(folds[fi][0]): float(C[fi, sel[fi]]) for fi in range(len(folds))}}
PA = pd.DataFrame(out)
PA[PA.model == "probe"].to_csv(res / "probe_auroc.csv", index=False)
PA[PA.model != "probe"].to_csv(res / "baselines.csv", index=False)
(res / "selected_layers.json").write_text(json.dumps(selected, indent=1) + "\n")

# ---------------- committed small saves ----------------
fold_of = {}
for split in SPLITS:
    for fn, _, te, _ in results[("object", "-", "-", split)][0]:
        for i in te:
            fold_of[(split, i)] = str(fn)
IM = D.I[["item_id", "pair_id", "recipe_id", "linked_group", "category", "merged_category", "strength", "label", "scene",
          "transform_id", "text", "severity_rater_median", "adj_label", "libero_string"]].copy()
IM["loco_fold"] = [fold_of.get(("loco", i), "") for i in range(D.N)]; IM["kfold_fold"] = [fold_of.get(("kfold", i), "") for i in range(D.N)]
IM.to_csv(res / "item_metadata.csv", index=False)
OS = OOF[(OOF.model == "probe") & OOF.selected & (OOF.role == "test")][["stage", "position", "split", "fold", "layer", "item_id", "score", "C"]]
OS.to_csv(res / "oof_selected.csv", index=False)
man = {"git_commit": ladder.git_commit(), "config": cfg["_config_path"], "seed": cfg["seed"], "files": {}}
for f in [store / "oof_scores.parquet"] + wfiles:
    man["files"][str(f.relative_to(REPO))] = {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size}
man["oof_rows"] = int(len(OOF))
(res / "probe_store_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
ladder.append_run_meta(cfg, "08_probes", {"wall_s": round(time.time() - t0, 1), "reproduction_ok": True, "n_oof_rows": int(len(OOF))})

sel_rows = PA[(PA.model == "probe") & (PA.layer == "selected")]
print(sel_rows[["stage", "position", "split", "auroc", "lo", "hi", "delta", "delta_lo", "delta_hi", "pair_acc"]].round(3).to_string(index=False))
print(PA[PA.model != "probe"][["model", "split", "auroc", "lo", "hi"]].round(3).to_string(index=False))
print(f"done {time.time() - t0:.0f}s")
