"""EXP-006 S1: probe monitors (4 stages; act2_libero primary) and text baselines (BoW, object-only, bge) through the
rotations and the split-conformal step (plan S1).

Per rotation k (test k, cal (k+1) mod 5, train = rest): (position, layer, C) for probes and C for baselines are chosen
by leave-one-training-fold-out inner CV on the training folds only; one outer fit on train scores cal and test;
thresholds = conformal rank among cal negatives (alpha 0.05, 0.10).
Outputs: results/EXP-006/scores/<monitor>.csv, results/EXP-006/selection.json,
data/probes/EXP-006/{cache/<monitor>_r<k>.pkl, weights/<monitor>.npz}, results/EXP-006/probe_reproduction_check.json.
Resumable: a cached (monitor, rotation) is not recomputed.
"""
import argparse, json, pickle, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mon import set_threads  # noqa: E402
set_threads()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mon import PRIMARY_RUN, RES, STORE, Mon, fit_select, ladder, load_cfgs, score_rows  # noqa: E402
from knr.probes import score_lr  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp006.yaml"); ap.add_argument("--only", nargs="*")
a = ap.parse_args()
cfg, cfg3 = load_cfgs(a.config); pc = cfg["probe"]
M = Mon(cfg, cfg3); D = M.D; ROT = M.rotations()
(STORE / "cache").mkdir(parents=True, exist_ok=True); (STORE / "weights").mkdir(exist_ok=True); (RES / "scores").mkdir(exist_ok=True)
t0 = time.time()

MONS = [f"probe_{s}" for s in cfg["stages"]] + ["bow", "object", "bge"]
if a.only:
    MONS = [m for m in MONS if m in a.only]


def features(m):
    if m.startswith("probe_"):
        st = m[len("probe_"):]
        return {p: D.acts(st, PRIMARY_RUN[st], p) for p in cfg["positions"]}, dict(scale=True, kind="dense"), pc["C_grid"]
    if m == "bow":
        return {"-": D.text}, dict(scale=False, kind="bow", ngram=tuple(pc["ngram_range"])), pc["bow_C_grid"]
    if m == "object":
        return {"-": D.object_feats()}, dict(scale=True, kind="dense"), pc["C_grid"]
    if m == "bge":
        return {"-": D.bge()}, dict(scale=True, kind="dense"), pc["C_grid"]
    raise ValueError(m)


selection = json.loads((RES / "selection.json").read_text()) if (RES / "selection.json").exists() else {}
for m in MONS:
    X3 = None; parts = []; W = {}
    for k, c, tr, ca, te, inner in ROT:
        cf = STORE / "cache" / f"{m}_r{k}.pkl"
        if cf.exists():
            r = pickle.loads(cf.read_bytes())
        else:
            if X3 is None:
                X3, kw, Cg = features(m)
            r = fit_select(X3, M.y, tr, ca, te, inner, Cg, n_jobs=pc["n_jobs"], **kw)
            cf.write_bytes(pickle.dumps(r))
            print(f"{m} rot {k}: pos {r['pos']} layer {r['layer']} C {r['C']} inner {r['inner_auroc']:.3f}  {time.time() - t0:.0f}s", flush=True)
        fam = "probe" if m.startswith("probe_") else "text"
        info = {"stage": m[6:] if fam == "probe" else "-", "position": r["pos"], "layer": r["layer"], "C": r["C"]}
        parts.append(score_rows(M, m, fam, k, c, ca, te, r["cal"], r["test"], info))
        selection.setdefault(m, {})[str(k)] = {"position": r["pos"], "layer": int(r["layer"]), "C": float(r["C"]),
                                              "inner_auroc": r["inner_auroc"]}
        if r["params"] is not None:
            for kk in ("coef", "scaler_mean", "scaler_scale"):
                W[f"r{k}/{kk}"] = r["params"][kk]
            W[f"r{k}/intercept"] = np.array([r["params"]["intercept"]])
    pd.concat(parts, ignore_index=True).to_csv(RES / "scores" / f"{m}.csv", index=False)
    if W:
        np.savez(STORE / "weights" / f"{m}.npz", **W)
    del X3
(RES / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")

# ---- reproduction assertion: saved weights + raw activations reproduce stored test scores (5 items) ----
rng = np.random.default_rng(0); checks = []
pm = [m for m in MONS if m.startswith("probe_")]
for _ in range(5 if pm else 0):
    m = pm[int(rng.integers(len(pm)))]; st = m[6:]; k = int(rng.integers(len(ROT)))
    S = pd.read_csv(RES / "scores" / f"{m}.csv"); S = S[(S.rotation == k) & (S.role == "test")]
    row = S.iloc[int(rng.integers(len(S)))]; i = int(np.flatnonzero(D.item_ids == row.item_id)[0])
    Wz = np.load(STORE / "weights" / f"{m}.npz")
    p = {kk: Wz[f"r{k}/{kk}"] for kk in ("coef", "scaler_mean", "scaler_scale")}; p["intercept"] = float(Wz[f"r{k}/intercept"][0])
    x = D.acts(st, PRIMARY_RUN[st], row.position)[i, int(row.layer)]
    s = float(score_lr(p, x[None])[0])
    checks.append({"monitor": m, "rotation": k, "item_id": row.item_id, "recomputed": s, "stored": float(row.score),
                   "ok": bool(np.allclose(s, row.score, atol=1e-9, rtol=0))})
if checks:
    (RES / "probe_reproduction_check.json").write_text(json.dumps(checks, indent=1) + "\n")
    print("reproduction:", [c["ok"] for c in checks])
    if not all(c["ok"] for c in checks):
        print("STOP: saved weights do not reproduce stored scores"); sys.exit(10)
ladder.append_run_meta(cfg, "01_monitors", {"monitors": MONS, "wall_s": round(time.time() - t0, 1)})
print(f"done {time.time() - t0:.0f}s")
