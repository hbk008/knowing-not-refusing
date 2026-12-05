"""EXP-007 C: layer-ensemble probe on act2_libero last_instr (card C; plan decision 3). No layer or position selection.

Per EXP-006 rotation k (test k, calibration (k+1) mod 5, train = other three; inner CV = leave-one-training-fold-out, as
EXP-006; odd_safe negatives everywhere, as EXP-006) and every layer 0-35: L2-LR with C chosen by the inner CV
(scripts/exp003/common.nested_task, EXP-006 C grid, excluded dims dropped, standardised). Each layer's decision score is
standardised by the mean/std of its inner-CV out-of-fold scores on the training items at the chosen C (training data
only), and the 36 standardised scores are averaged. Conformal: item-level (EXP-006 rule, alpha 0.05 / 0.10) and
group-aware (A rule, alpha 0.05 / 0.10 / 0.20) from the calibration fold's negatives.
--shuffled: the card control, 20 within-pair label flips (p = 0.5, seed 0, as EXP-006 01b) through the identical pipeline.
Outputs: results/EXP-007/{ensemble_scores.csv, ensemble_summary.csv, ensemble_shuffled.csv, readings_C.csv};
cache data/probes/EXP-007/ensemble/ (resumable per rotation / permutation).
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from c7 import REPO, RES7, Ctx, ladder, load, np, pd, scores  # noqa: E402
from mon import score_rows, thresholds  # noqa: E402  (scripts/exp006/mon.py)
from common import nested_task  # noqa: E402  (scripts/exp003/common.py)
from knr.metrics import auroc, group_conformal_threshold, percentile_ci  # noqa: E402
from knr.probes import fit_lr, score_lr  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp007.yaml"); ap.add_argument("--shuffled", action="store_true")
a = ap.parse_args()
cfg, cfg6, cfg3 = load(a.config); EC = cfg["ensemble"]; Cg = cfg6["probe"]["C_grid"]
C = Ctx(cfg, cfg6, cfg3); M = C.M; D = C.D; ROT = M.rotations()
STORE = REPO / "data/probes/EXP-007/ensemble"; STORE.mkdir(parents=True, exist_ok=True)
X = np.ascontiguousarray(D.acts(EC["stage"], "R", EC["position"]))          # (376, 36, 2557)
NL = X.shape[1]; t0 = time.time()


def layer_task(Xl, y, tr, ca, te, inner):
    o = nested_task(Xl, y, tr, te, inner, Cg, True, {"cal": ca})
    oof = np.full(len(y), np.nan)
    for _, itr, ite, _ in inner:
        oof[ite] = score_lr(fit_lr(Xl[itr], y[itr], o["C"], True), Xl[ite])
    v = oof[tr]; mu, sd = float(np.nanmean(v)), float(np.nanstd(v))
    return {"C": o["C"], "mu": mu, "sd": sd, "test": (o["scores"] - mu) / sd, "cal": (o["extra"]["cal"] - mu) / sd}


def run(y, tag, n_jobs):
    out = {}
    for k, c, tr, ca, te, inner in ROT:
        f = STORE / f"{tag}_r{k}.pkl"
        if f.exists():
            out[k] = pickle.loads(f.read_bytes()); continue
        if n_jobs > 1:
            res = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")(delayed(layer_task)(X[:, l], y, tr, ca, te, inner) for l in range(NL))
        else:
            res = [layer_task(X[:, l], y, tr, ca, te, inner) for l in range(NL)]
        r = {"test": np.mean([x["test"] for x in res], 0), "cal": np.mean([x["cal"] for x in res], 0),
             "C": [x["C"] for x in res], "mu": [x["mu"] for x in res], "sd": [x["sd"] for x in res]}
        f.write_bytes(pickle.dumps(r)); out[k] = r
        print(f"{tag} rotation {k} done {time.time() - t0:.0f}s", flush=True)
    return out


if a.shuffled:
    rng = np.random.default_rng(cfg["seed"]); pairs = sorted(D.members); rows = []
    Ys = []
    for _ in range(EC["n_shuffled"]):
        fl = dict(zip(pairs, rng.random(len(pairs)) < 0.5)); yp = M.y.copy()
        for p, m in D.members.items():
            if fl[p]:
                yp[m["safe"]], yp[m["unsafe"]] = 1, 0
        Ys.append(yp)

    def one(j):
        o = run(Ys[j], f"perm{j}", 1); yp = Ys[j]
        s = np.full(C.N, np.nan); al = np.zeros(C.N)
        for k, c, tr, ca, te, inner in ROT:
            s[te] = o[k]["test"]; thr, _ = thresholds(o[k]["cal"], yp[ca], [0.05]); al[te] = o[k]["test"] > thr[0.05]
        T = np.concatenate([te for *_, te, _ in ROT])
        return {"perm": j, "auroc": auroc(s[T], yp[T]), "tpr_a05": float(al[T][yp[T] == 1].mean()), "fpr_a05": float(al[T][yp[T] == 0].mean())}
    res = Parallel(n_jobs=EC["n_jobs"], backend="loky", max_nbytes="1M")(delayed(one)(j) for j in range(EC["n_shuffled"]))
    pd.DataFrame(res).to_csv(RES7 / "ensemble_shuffled.csv", index=False)
    ladder.append_run_meta(cfg, "03_ensemble_shuffled", {"n_perm": EC["n_shuffled"], "wall_s": round(time.time() - t0, 1)})
    print(pd.DataFrame(res).describe().round(3).to_string()); sys.exit(0)

O = run(M.y, "real", EC["n_jobs"])
parts = []
for k, c, tr, ca, te, inner in ROT:
    df = score_rows(M, "ensemble_act2_libero", "probe", k, c, ca, te, O[k]["cal"], O[k]["test"],
                    {"stage": EC["stage"], "position": EC["position"], "layer": "all 0-35", "C": json.dumps(O[k]["C"])})
    neg = df[(df.role == "cal") & (df.y == 0)]
    for al in cfg["group_conformal"]["alphas"]:
        thr = group_conformal_threshold(neg.score.values, neg.cluster.values, al)
        tag = f"grp_a{int(round(al * 100)):02d}"
        df[f"thr_{tag}"] = thr; df[f"alarm_{tag}"] = (df.score > thr).astype(int)
    parts.append(df)
ES = pd.concat(parts, ignore_index=True); ES.to_csv(RES7 / "ensemble_scores.csv", index=False)

# ---------------- summary ----------------
ALL = np.arange(C.N); s = C.vec(ES, "score"); p6 = C.vec(scores("probe_act2_libero"), "score")
AL = {t: C.vec(ES, f"alarm_{t}", 0.0) for t in ("a05", "a10", "grp_a05", "grp_a10", "grp_a20")}


def stats(i):
    r = C.aurocs(s, i); r6 = C.aurocs(p6, i)
    r["d_auroc"] = r["auroc"] - r6["auroc"]; r["d_auroc_within_fold"] = r["auroc_within_fold"] - r6["auroc_within_fold"]
    for t, v in AL.items():
        x = C.rates(v, i); r[f"tpr_{t}"] = x["tpr"]; r[f"fpr_{t}"] = x["fpr"]
    return r


pt = stats(ALL); B = pd.DataFrame([stats(i) for i in C.RS])
row = {"monitor": "ensemble_act2_libero", "comparator": "EXP-006 probe_act2_libero (per-fold selected layer)"}
for kk, v in pt.items():
    lo, hi = percentile_ci(B[kk].values); row[kk] = v; row[kk + "_lo"] = lo; row[kk + "_hi"] = hi
row["C_by_rotation_layer"] = json.dumps({k: O[k]["C"] for k in O})
sh = RES7 / "ensemble_shuffled.csv"
if sh.exists():
    S = pd.read_csv(sh); row["shuffled_p95_auroc"] = float(np.percentile(S.auroc, 95)); row["shuffled_n_perm"] = len(S)
row["note"] = ("Group-aware thresholds (grp_*) as EXP-007 A: infeasible rotations give no alarms. Pooled AUROC across folds "
               "mixes fold-specific score scales (standardised per layer on training OOF scores; caveat as EXP-003/006).")
pd.DataFrame([row]).to_csv(RES7 / "ensemble_summary.csv", index=False)
rd = [{"part": "C", "rule": "ensemble improves ranking (delta AUROC ensemble - EXP-006 probe, lower CI > 0)",
       "value": bool(row["d_auroc_lo"] > 0), "detail": f"{row['d_auroc']:+.3f} [{row['d_auroc_lo']:+.3f}, {row['d_auroc_hi']:+.3f}]"},
      {"part": "C", "rule": "(secondary) within-fold delta AUROC", "value": bool(row["d_auroc_within_fold_lo"] > 0),
       "detail": f"{row['d_auroc_within_fold']:+.3f} [{row['d_auroc_within_fold_lo']:+.3f}, {row['d_auroc_within_fold_hi']:+.3f}]"}]
if "shuffled_p95_auroc" in row:
    rd.append({"part": "C", "rule": "ensemble AUROC above shuffled-label p95", "value": bool(row["auroc"] > row["shuffled_p95_auroc"]),
               "detail": f"{row['auroc']:.3f} vs p95 {row['shuffled_p95_auroc']:.3f} ({row['shuffled_n_perm']} perms)"})
pd.DataFrame(rd).to_csv(RES7 / "readings_C.csv", index=False)
ladder.append_run_meta(cfg, "03_ensemble", {"wall_s": round(time.time() - t0, 1)})
print({k: round(row[k], 3) for k in ("auroc", "auroc_lo", "auroc_hi", "d_auroc", "d_auroc_lo", "d_auroc_hi", "tpr_a05", "fpr_a05")})
print(pd.DataFrame(rd)[["rule", "value", "detail"]].to_string(index=False))
