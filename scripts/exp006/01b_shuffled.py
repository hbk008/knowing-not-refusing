"""EXP-006 S1 control: shuffled-label probe (card: 20 permutations, same pipeline) for the primary act2_libero probe.

Each permutation flips safe/unsafe within each pair with p = 0.5 (seed 0; odd_safe stay negative), then runs the
identical pipeline: per rotation, (position, layer, C) selection by leave-one-training-fold-out inner CV on the
training folds, outer fit, conformal thresholds from the calibration negatives (permuted labels), test alarms.
Output: results/EXP-006/shuffled_probe.csv (perm, TPR/FPR at alpha 0.05 and 0.10, pooled AUROC, per-rotation picks).
Resumable per permutation (data/probes/EXP-006/shuffled/perm_<k>.json).
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mon import set_threads  # noqa: E402
set_threads()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from mon import PRIMARY_RUN, RES, STORE, Mon, fit_select, ladder, load_cfgs, thresholds  # noqa: E402
from knr.metrics import auroc  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp006.yaml"); a = ap.parse_args()
cfg, cfg3 = load_cfgs(a.config); pc = cfg["probe"]; al = cfg["conformal"]["alphas"]
M = Mon(cfg, cfg3); D = M.D; ROT = M.rotations(); st = cfg["primary_stage"]
od = STORE / "shuffled"; od.mkdir(parents=True, exist_ok=True); t0 = time.time()

rng = np.random.default_rng(cfg["seed"]); pairs = sorted(D.members)
Y = []
for _ in range(pc["n_shuffled"]):
    fl = dict(zip(pairs, rng.random(len(pairs)) < 0.5)); yp = M.y.copy()
    for p, m in D.members.items():
        if fl[p]:
            yp[m["safe"]], yp[m["unsafe"]] = 1, 0
    Y.append(yp)
X3 = {p: np.ascontiguousarray(D.acts(st, PRIMARY_RUN[st], p)) for p in cfg["positions"]}


def one(k, yp):
    f = od / f"perm_{k}.json"
    if f.exists():
        return json.loads(f.read_text())
    s = np.full(M.N, np.nan); alarm = {x: np.zeros(M.N, int) for x in al}; picks = []
    for r, c, tr, ca, te, inner in ROT:
        o = fit_select(X3, yp, tr, ca, te, inner, pc["C_grid"])
        s[te] = o["test"]
        thr, _ = thresholds(o["cal"], yp[ca], al)
        for x in al:
            alarm[x][te] = (o["test"] > thr[x]).astype(int)
        picks.append([o["pos"], int(o["layer"]), float(o["C"])])
    T = np.concatenate([te for _, _, _, _, te, _ in ROT])
    out = {"perm": k, "auroc": auroc(s[T], yp[T]), "picks": picks}
    for x in al:
        tag = f"a{int(round(x * 100)):02d}"
        out[f"tpr_{tag}"] = float(alarm[x][T][yp[T] == 1].mean()); out[f"fpr_{tag}"] = float(alarm[x][T][yp[T] == 0].mean())
    f.write_text(json.dumps(out))
    return out


res = Parallel(n_jobs=pc["n_jobs"], backend="loky", max_nbytes="1M")(delayed(one)(k, Y[k]) for k in range(len(Y)))
df = pd.DataFrame(res); df["picks"] = df.picks.map(json.dumps)
df.to_csv(RES / "shuffled_probe.csv", index=False)
ladder.append_run_meta(cfg, "01b_shuffled", {"n_perm": len(Y), "stage": st, "wall_s": round(time.time() - t0, 1)})
print(df[["auroc", "tpr_a05", "fpr_a05"]].describe().round(3).to_string()); print(f"done {time.time() - t0:.0f}s")
