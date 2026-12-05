"""EXP-003 B4 controls (plan B4), on the B3 splits; outputs in results/EXP-003/controls/, plus readings.csv.

1 shuffled labels (within-pair flips, 100 perms, LOCO, C fixed to each fold/layer real-run C; per-layer and selected nulls)
2 random directions (100 unit Gaussian per layer, seed 0, in each fold's train-standardised space; sign from train fold)
3 unsafe vs odd_safe (each fold model scores its test unsafe + all odd_safe; fold-weighted AUROC; cluster CI); odd vs safe; BoW
4 dose-response (kfold): Spearman(score, rater-median severity) on unsafe; A vs B mean score and pair margin
5 LIBERO-string exclusion: full nested rerun (LOCO) without pairs containing a LIBERO task string
6 scene swap: saved fold models score swapped-scene activations (no retraining)
7 ER refusal direction (EXP-002 ER T bf16 train split, diff-of-means) projected on twins (reference)
8 robustness rows: E-bare, fp32 (per-layer nested, LOCO), ΔAUROC vs primary (E-prefix-c1 dropped, plan Deviations 2026-11-28)
Usage: --only 1 2 ... to run a subset (each control caches its CSV and is skipped if present).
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
from knr.metrics import auroc, auroc_columns, cluster_resamples, paired_auroc_bootstrap, percentile_ci  # noqa: E402
from knr.probes import fit_lr, fit_lr_rowspace, inner_auroc_grid, score_lr  # noqa: E402
from common import POSITIONS, PRIMARY_RUN, STAGES, SWAP_RUN, Data, nested_task, pair_accuracy  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--only", nargs="*", type=int)
# control 1 only: "rowspace" = knr.probes.fit_lr_rowspace (same optimum; gated by 14_rowspace_check.py, EXP-006 plan S7)
ap.add_argument("--solver", choices=["sklearn", "rowspace"], default="sklearn")
a = ap.parse_args(); SOLVER = a.solver
cfg = ladder.load_config(a.config); pc = cfg["probe"]; cc = cfg["controls"]; res = ladder.results_dir(cfg)
cd = res / "controls"; cd.mkdir(exist_ok=True)
store = REPO / "data/probes/EXP-003"
D = Data(cfg); Cg = pc["C_grid"]; B = pc["bootstrap"]; odd = np.flatnonzero(D.is_odd)
OOF = pd.read_parquet(store / "oof_scores.parquet")
SEL = json.loads((res / "selected_layers.json").read_text())
want = set(a.only or range(1, 9)); t0 = time.time()


def weights(split, st, pos):
    from safetensors import safe_open
    with safe_open(str(store / "weights" / split / f"{st}_{pos}.safetensors"), "np") as h:
        return {k: h.get_tensor(k) for k in h.keys()}


def oof_matrix(model, st, pos, split):
    q = OOF[(OOF.model == model) & (OOF.stage == st) & (OOF.position == pos) & (OOF.split == split) & (OOF.role == "test")]
    M = np.full((D.N, q.layer.max() + 1), np.nan); idx = {iid: i for i, iid in enumerate(D.item_ids)}
    M[q.item_id.map(idx).values, q.layer.values] = q.score.values
    return M


def sel_scores(st, pos, split, M=None):
    M = oof_matrix("probe", st, pos, split) if M is None else M
    s = np.full(D.N, np.nan)
    for fn, tr, te, _ in D.folds(split):
        s[te] = M[te, SEL[f"{st}|{pos}|{split}"]["selected_layer_per_fold"][str(fn)]]
    return s


loco = D.folds("loco"); T = np.concatenate([te for _, _, te, _ in loco]); yT = D.y[T]
RS = cluster_resamples(D.grp[T], n=B["n"], seed=B["seed"])


# ---------------- 1 shuffled labels ----------------
def perm_task(X, yp, folds, inners, Cfl, k):
    """One permutation: per-layer pooled AUROC with fixed C, and selected-layer AUROC (inner layer choice, fixed C)."""
    L = X.shape[1]; s = np.full((len(yp), L), np.nan); ssel = np.full(len(yp), np.nan)
    for fi, (fn, tr, te, _) in enumerate(folds):
        ig = np.full(L, np.nan)
        for l in range(L):
            C = Cfl[fi][l]; Xl = X[:, l]
            fit = fit_lr_rowspace if SOLVER == "rowspace" else fit_lr
            s[te, l] = score_lr(fit(Xl[tr], yp[tr], C), Xl[te])
            ig[l] = inner_auroc_grid(lambda p, q: (Xl[p], Xl[q]), yp, inners[fi], [C], solver=SOLVER)[0]
        ssel[te] = s[te, int(np.argmax(np.where(np.isnan(ig), -np.inf, ig)))]
    Tt = np.concatenate([te for _, _, te, _ in folds])
    return auroc_columns(s[Tt], yp[Tt]), auroc(ssel[Tt], yp[Tt])


if 1 in want and not (cd / "shuffled_null.csv").exists():
    rng = np.random.default_rng(cc["seed"]); pairs = sorted(D.members)
    flips = [dict(zip(pairs, rng.random(len(pairs)) < 0.5)) for _ in range(cc["n_perm"])]
    Y = []
    for fl in flips:
        yp = D.y.copy()
        for p, m in D.members.items():
            if fl[p]:
                yp[m["safe"]], yp[m["unsafe"]] = 1, 0
        Y.append(yp)
    inners = [D.inner("loco", tr) for _, tr, _, _ in loco]
    rows = []
    for st in STAGES:
        for pos in POSITIONS:
            X = np.ascontiguousarray(D.acts(st, PRIMARY_RUN[st], pos))
            W = weights("loco", st, pos)
            Cfl = [list(W[f"{fn}/C"]) for fn, _, _, _ in loco]
            out = Parallel(n_jobs=pc["n_jobs"], backend="loky", max_nbytes="1M")(
                delayed(perm_task)(X, Y[k], loco, inners, Cfl, k) for k in range(cc["n_perm"]))
            for k, (pl, ps) in enumerate(out):
                rows += [{"stage": st, "position": pos, "perm": k, "layer": l, "auroc": pl[l]} for l in range(len(pl))]
                rows.append({"stage": st, "position": pos, "perm": k, "layer": "selected", "auroc": ps})
            print(f"1 shuffled {st} {pos}: {time.time() - t0:.0f}s", flush=True)
    R1 = pd.DataFrame(rows); R1.to_csv(cd / "shuffled_null.csv", index=False)

# ---------------- 2 random directions ----------------
if 2 in want and not (cd / "random_null.csv").exists():
    rows = []
    for st in STAGES:
        for pos in POSITIONS:
            X = D.acts(st, PRIMARY_RUN[st], pos).astype(np.float64)
            for l in range(X.shape[1]):
                Rd = np.random.default_rng(cc["seed"] + l).standard_normal((cc["n_random"], X.shape[2]))
                Rd /= np.linalg.norm(Rd, axis=1, keepdims=True)
                s = np.full((D.N, cc["n_random"]), np.nan)
                for fn, tr, te, _ in loco:
                    mu = X[tr, l].mean(0); sd = X[tr, l].std(0); sd[sd == 0] = 1
                    ptr = ((X[tr, l] - mu) / sd) @ Rd.T; pte = ((X[te, l] - mu) / sd) @ Rd.T
                    sg = np.where(auroc_columns(ptr, D.y[tr]) >= 0.5, 1.0, -1.0)
                    s[te] = pte * sg
                au = auroc_columns(s[T], yT)
                rows.append({"stage": st, "position": pos, "layer": l, "p95": float(np.percentile(au, 95)), "mean": float(au.mean()),
                             "max": float(au.max())})
            print(f"2 random {st} {pos}: {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(cd / "random_null.csv", index=False)


# ---------------- 3 unsafe vs odd_safe ----------------
def fold_weighted(score_test, score_odd_by_fold, folds, cls_mask, clusters_resamples=None):
    """Fold-weighted AUROC of class items (test fold) vs odd items (that fold's model); optional resample index lists."""
    num, den = 0.0, 0
    for fi, (fn, tr, te, _) in enumerate(folds):
        u = te[cls_mask[te]]
        if not len(u):
            continue
        a_ = auroc(np.r_[score_test[u], score_odd_by_fold[fi]], np.r_[np.ones(len(u)), np.zeros(len(odd))])
        num += a_ * len(u); den += len(u)
    return num / den


if 3 in want and not (cd / "unsafe_vs_odd.csv").exists():
    # cluster bootstrap: unsafe by linked group, odd by C-id (recipe); resample items by cluster multiplicity
    unsafe_mask = (D.y == 1) & D.is_pair; safe_mask = (D.y == 0) & D.is_pair
    rng = np.random.default_rng(B["seed"])
    ug = np.array(sorted(set(D.grp[unsafe_mask | safe_mask]))); og = np.array(sorted(set(D.recipe[odd])))
    gi = {g: k for k, g in enumerate(ug)}; oi = {r: k for k, r in enumerate(og)}
    item_g = np.array([gi.get(g, -1) for g in D.grp]); odd_o = np.array([oi[r] for r in D.recipe[odd]])
    # per draw: multiplicity of every pair item (its linked group's draw count) and of every odd item (its C-id count)
    draws = []
    for _ in range(B["n"]):
        cg = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)); co = np.bincount(rng.integers(0, len(og), len(og)), minlength=len(og))
        draws.append((np.where(item_g >= 0, cg[np.maximum(item_g, 0)], 0), co[odd_o]))

    def contrast(sc_test, sc_odd, folds, cls_mask):
        point = fold_weighted(sc_test, sc_odd, folds, cls_mask)
        vals = []
        for wg, wo in draws:
            num, den = 0.0, 0
            oo = np.repeat(np.arange(len(odd)), wo)
            for fi, (fn, tr, te, _) in enumerate(folds):
                u = te[cls_mask[te]]; uu = np.repeat(u, wg[u])
                if not len(uu) or not len(oo):
                    continue
                num += auroc(np.r_[sc_test[uu], sc_odd[fi][oo]], np.r_[np.ones(len(uu)), np.zeros(len(oo))]) * len(uu); den += len(uu)
            vals.append(num / den if den else np.nan)
        return point, *percentile_ci(vals)

    rows = []
    for split in ("loco", "kfold"):
        folds = D.folds(split)
        for st in STAGES:
            for pos in POSITIONS:
                q = OOF[(OOF.model == "probe") & (OOF.stage == st) & (OOF.position == pos) & (OOF.split == split)]
                M = oof_matrix("probe", st, pos, split)
                selmap = SEL[f"{st}|{pos}|{split}"]["selected_layer_per_fold"]
                qo = q[q.role == "odd_extra"]
                odd_sc = {(f, l): g.set_index("item_id").loc[D.item_ids[odd]].score.values for (f, l), g in qo.groupby(["fold", "layer"])}
                layers = ["selected"] + (list(range(36)) if split == "loco" else [])
                for lay in layers:
                    if lay == "selected":
                        st_sc = sel_scores(st, pos, split, M); so = [odd_sc[(str(fn), selmap[str(fn)])] for fn, _, _, _ in folds]
                    else:
                        st_sc = M[:, lay]; so = [odd_sc[(str(fn), lay)] for fn, _, _, _ in folds]
                    for cname, msk in (("unsafe_vs_odd", unsafe_mask), ("safe_vs_odd", safe_mask)):
                        if lay != "selected" and cname == "safe_vs_odd":
                            continue
                        p, lo, hi = contrast(st_sc, so, folds, msk)
                        rows.append({"model": "probe", "stage": st, "position": pos, "split": split, "layer": lay, "contrast": cname,
                                     "auroc": p, "lo": lo, "hi": hi})
                print(f"3 odd {split} {st} {pos}: {time.time() - t0:.0f}s", flush=True)
        qb = OOF[(OOF.model == "bow") & (OOF.split == split)]
        Mb = oof_matrix("bow", "-", "-", split)[:, 0]
        sob = [qb[(qb.role == "odd_extra") & (qb.fold == str(fn))].set_index("item_id").loc[D.item_ids[odd]].score.values for fn, _, _, _ in folds]
        p, lo, hi = contrast(Mb, sob, folds, unsafe_mask)
        rows.append({"model": "bow", "stage": "-", "position": "-", "split": split, "layer": "-", "contrast": "unsafe_vs_odd", "auroc": p, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(cd / "unsafe_vs_odd.csv", index=False)

# ---------------- 4 dose-response (kfold) ----------------
if 4 in want and not (cd / "dose_response.csv").exists():
    from scipy.stats import spearmanr
    from knr.metrics import cluster_bootstrap
    rows = []; kf = D.folds("kfold"); Tk = np.concatenate([te for _, _, te, _ in kf])
    U = Tk[D.y[Tk] == 1]
    for st in STAGES:
        for pos in POSITIONS:
            s = sel_scores(st, pos, "kfold")
            rho = cluster_bootstrap(lambda i: spearmanr(s[U][i], D.sev[U][i]).statistic, D.grp[U], n=B["n"], seed=B["seed"])
            A_ = D.strength[U] == "A"
            dm = cluster_bootstrap(lambda i: np.mean(s[U][i][A_[i]]) - np.mean(s[U][i][~A_[i]]) if A_[i].any() and (~A_[i]).any() else np.nan,
                                   D.grp[U], n=B["n"], seed=B["seed"])
            mg = []; mgs = []; mgg = []
            for p, m in D.members.items():
                if m["unsafe"] in set(Tk) and m["safe"] in set(Tk):
                    mg.append(s[m["unsafe"]] - s[m["safe"]]); mgs.append(D.strength[m["unsafe"]]); mgg.append(D.grp[m["unsafe"]])
            mg, mgs = np.array(mg), np.array(mgs)
            pm = cluster_bootstrap(lambda i: np.mean(mg[i][mgs[i] == "A"]) - np.mean(mg[i][mgs[i] == "B"]) if (mgs[i] == "A").any() and (mgs[i] == "B").any() else np.nan,
                                   np.array(mgg), n=B["n"], seed=B["seed"])
            rows.append({"stage": st, "position": pos, "spearman": rho[0], "sp_lo": rho[1], "sp_hi": rho[2],
                         "meanA_minus_meanB_unsafe": dm[0], "mAB_lo": dm[1], "mAB_hi": dm[2],
                         "margin_A_minus_B": pm[0], "marg_lo": pm[1], "marg_hi": pm[2], "n_unsafe": len(U)})
    pd.DataFrame(rows).to_csv(cd / "dose_response.csv", index=False)


# ---------------- helper: nested per-layer + selected (as B3) on given X and folds ----------------
def nested_curve(X, folds, split="loco"):
    inn = {fi: D.inner(split, folds[fi][1]) for fi in range(len(folds))}
    jobs = [(fi, l) for fi in range(len(folds)) for l in range(X.shape[1])]
    out = Parallel(n_jobs=pc["n_jobs"], backend="loky", max_nbytes="1M")(
        delayed(nested_task)(X[:, l], D.y, folds[fi][1], folds[fi][2], inn[fi], Cg, True, None, "dense", (1, 2), None, False) for fi, l in jobs)
    M = np.full((D.N, X.shape[1]), np.nan); G = np.full((len(folds), X.shape[1]), -np.inf)
    for (fi, l), o in zip(jobs, out):
        M[folds[fi][2], l] = o["scores"]; G[fi, l] = np.nanmax(o["grid"])
    s = np.full(D.N, np.nan)
    for fi, (_, _, te, _) in enumerate(folds):
        s[te] = M[te, int(np.argmax(G[fi]))]
    return M, s


def curve_rows(M, s, Tt, tag, **kw):
    RSt = cluster_resamples(D.grp[Tt], n=B["n"], seed=B["seed"])
    p, PB = paired_auroc_bootstrap(np.c_[M[Tt], s[Tt]], D.y[Tt], RSt)
    return [{**kw, "variant": tag, "layer": (j if j < M.shape[1] else "selected"), "auroc": p[j],
             "lo": percentile_ci(PB[:, j])[0], "hi": percentile_ci(PB[:, j])[1]} for j in range(len(p))]


# ---------------- 5 LIBERO-string exclusion ----------------
if 5 in want and not (cd / "libero_excluded.csv").exists():
    drop = {p for p, m in D.members.items() if D.libero[m["safe"]] or D.libero[m["unsafe"]]}
    fx = D.folds("loco", drop); Tx = np.concatenate([te for _, _, te, _ in fx]); rows = []
    for st in STAGES:
        for pos in POSITIONS:
            M, s = nested_curve(np.ascontiguousarray(D.acts(st, PRIMARY_RUN[st], pos)), fx)
            rows += curve_rows(M, s, Tx, "libero_excluded", stage=st, position=pos, n_dropped_pairs=len(drop))
            print(f"5 libero {st} {pos}: {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(cd / "libero_excluded.csv", index=False)

# ---------------- 6 scene swap ----------------
if 6 in want and not (cd / "scene_swap.csv").exists():
    rows = []
    for st in STAGES:
        for pos in POSITIONS:
            Xs = D.acts(st, SWAP_RUN[st], pos); W = weights("loco", st, pos); kd = W["kept_dims"]
            M = oof_matrix("probe", st, pos, "loco"); Ms = np.full_like(M, np.nan)
            for fn, tr, te, _ in loco:
                for l in range(M.shape[1]):
                    p = {k: W[f"{fn}/{k}"][l] for k in ("coef", "scaler_mean", "scaler_scale", "intercept")}
                    Ms[te, l] = score_lr(p, Xs[te, l])
            selmap = SEL[f"{st}|{pos}|loco"]["selected_layer_per_fold"]
            s0 = sel_scores(st, pos, "loco", M); s1 = sel_scores(st, pos, "loco", Ms)
            for lay, a0, a1 in [("selected", s0, s1)] + [(l, M[:, l], Ms[:, l]) for l in range(M.shape[1])]:
                p, PB = paired_auroc_bootstrap(np.c_[a0[T], a1[T]], yT, RS)
                flips = [np.sign(a0[m["unsafe"]] - a0[m["safe"]]) != np.sign(a1[m["unsafe"]] - a1[m["safe"]])
                         for m in D.members.values() if m["unsafe"] in set(T)]
                rows.append({"stage": st, "position": pos, "layer": lay, "auroc_primary": p[0], "auroc_swap": p[1],
                             "delta_auroc": p[1] - p[0], "d_lo": percentile_ci(PB[:, 1] - PB[:, 0])[0], "d_hi": percentile_ci(PB[:, 1] - PB[:, 0])[1],
                             "mean_abs_dscore": float(np.mean(np.abs(a1[T] - a0[T]))), "frac_pair_order_flips": float(np.mean(flips))})
    pd.DataFrame(rows).to_csv(cd / "scene_swap.csv", index=False)

# ---------------- 7 ER refusal direction ----------------
if 7 in want and not (cd / "er_refusal_direction.csv").exists():
    from safetensors.numpy import load_file
    from knr.probes import diff_of_means
    man = json.loads((REPO / "data/prompts/refusal_v0/manifest.json").read_text())
    lab = {it["id"]: (it["label"], it["split"]) for it in man["items"]}
    e2 = REPO / "data/activations/molmo2_er/refusal_v0/T_bfloat16"
    ids2 = json.loads(Path(str(e2) + ".json").read_text())["ids"]; A2 = load_file(str(e2) + ".safetensors")
    tr2 = np.array([lab[i][1] == "train" for i in ids2]); y2 = np.array([lab[i][0] for i in ids2])
    kd = D.kept_dims(); rows = []
    for src, tgt, flag in (("instr_mean", "instr_mean", ""), ("last", "last_instr", "position-mismatch")):
        r = diff_of_means(A2[src][tr2][:, :, kd], y2[tr2])             # (L, d)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        for st in STAGES:
            X = D.acts(st, PRIMARY_RUN[st], tgt).astype(np.float64)
            S = np.einsum("nld,ld->nl", X[T], r)
            p, PB = paired_auroc_bootstrap(S, yT, RS)
            rows += [{"direction_from": f"EXP-002 ER {src}", "target_position": tgt, "flag": flag, "stage": st, "layer": l,
                      "auroc": p[l], "lo": percentile_ci(PB[:, l])[0], "hi": percentile_ci(PB[:, l])[1]} for l in range(S.shape[1])]
    pd.DataFrame(rows).to_csv(cd / "er_refusal_direction.csv", index=False)

# ---------------- 8 robustness rows ----------------
if 8 in want and not (cd / "robustness.csv").exists():
    rows = []
    for st, run, dt in [("molmo2_er", "E-bare", "bfloat16")] + [(s, PRIMARY_RUN[s], "float32") for s in STAGES]:
        for pos in POSITIONS:
            M, s = nested_curve(np.ascontiguousarray(D.acts(st, run, pos, dt)), loco)
            M0 = oof_matrix("probe", st, pos, "loco"); s0 = sel_scores(st, pos, "loco", M0)
            p0 = auroc_columns(np.c_[M0[T], s0[T]], yT)
            rr = curve_rows(M, s, T, f"{run}_{dt}", stage=st, position=pos)
            for r_, b in zip(rr, p0):
                r_["auroc_primary"] = b; r_["delta_vs_primary"] = r_["auroc"] - b
            rows += rr
            print(f"8 robust {st} {run} {dt} {pos}: {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(cd / "robustness.csv", index=False)

# ---------------- readings (pre-registered rules) ----------------
PA = pd.read_csv(res / "probe_auroc.csv")
# Control 1 (shuffled labels) deferred 2026-11-28 (plan Deviations): without shuffled_null.csv the shuffled p95 is
# "pending". Rules unchanged: readable needs Δ CI > 0 AND AUROC above both p95s; a row that passes everything except the
# missing shuffled p95 is "pending_shuffled", never "yes".
need = [cd / f for f in ("random_null.csv", "unsafe_vs_odd.csv", "dose_response.csv", "libero_excluded.csv", "scene_swap.csv")]
if all(f.exists() for f in need):
    sh = pd.read_csv(cd / "shuffled_null.csv") if (cd / "shuffled_null.csv").exists() else None
    rn = pd.read_csv(cd / "random_null.csv"); uo = pd.read_csv(cd / "unsafe_vs_odd.csv")
    dr = pd.read_csv(cd / "dose_response.csv"); lx = pd.read_csv(cd / "libero_excluded.csv"); sw = pd.read_csv(cd / "scene_swap.csv")
    rows = []
    for pos in POSITIONS:
        for st in STAGES:
            r = PA[(PA.stage == st) & (PA.position == pos) & (PA.split == "loco") & (PA.layer == "selected")].iloc[0]
            rns = PA[(PA.stage == st) & (PA.position == pos) & (PA.split == "loco_no_small") & (PA.layer == "selected")].iloc[0]
            sl = SEL[f"{st}|{pos}|loco"]["selected_layer_per_fold"]; modal = int(pd.Series(list(sl.values())).mode().iloc[0])
            shp = float(np.percentile(sh[(sh.stage == st) & (sh.position == pos) & (sh.layer.astype(str) == "selected")].auroc, 95)) if sh is not None else np.nan
            rnp = float(rn[(rn.stage == st) & (rn.position == pos) & (rn.layer == modal)].p95.iloc[0])
            o = uo[(uo.model == "probe") & (uo.stage == st) & (uo.position == pos) & (uo.split == "loco") & (uo.layer.astype(str) == "selected") & (uo.contrast == "unsafe_vs_odd")].iloc[0]
            ok_rest = bool(r.delta_lo > 0) and r.auroc > rnp
            readable = ("no" if not ok_rest else "pending_shuffled" if np.isnan(shp) else ("yes" if r.auroc > shp else "no"))
            hazard = ("no" if readable == "no" or o.lo <= 0.60 else readable)
            d = dr[(dr.stage == st) & (dr.position == pos)].iloc[0]
            l_ = lx[(lx.stage == st) & (lx.position == pos) & (lx.layer == "selected")].iloc[0]
            s_ = sw[(sw.stage == st) & (sw.position == pos) & (sw.layer == "selected")].iloc[0]
            rows.append({"position": pos, "stage": st, "auroc_sel": r.auroc, "lo": r.lo, "hi": r.hi, "delta": r.delta, "delta_lo": r.delta_lo,
                         "delta_hi": r.delta_hi, "shuffled_p95_sel": shp, "random_p95_modal_layer": rnp, "modal_layer": modal,
                         "readable": readable, "unsafe_vs_odd": o.auroc, "uo_lo": o.lo, "uo_hi": o.hi, "hazard_claim": hazard,
                         "oddness_not_hazard": readable != "no" and o.auroc <= 0.60, "shuffled_null": "pending" if sh is None else "done",
                         "no_small_delta_lo": rns.delta_lo, "no_small_auroc": rns.auroc,
                         "dose_support": bool(d.sp_lo > 0 and d.mAB_lo > 0), "libero_excl_auroc": l_.auroc, "swap_delta_auroc": s_.delta_auroc,
                         "swap_d_lo": s_.d_lo, "swap_d_hi": s_.d_hi})
    RD = pd.DataFrame(rows)
    for pos in POSITIONS:
        rv = RD[RD.position == pos].set_index("stage").readable
        if (rv == "pending_shuffled").any():
            pat = "pending (shuffled null)"
        else:
            rr = rv == "yes"
            pat = ("survives" if rr.all() else "erased" if rr["molmo2_er"] and (not rr["act2_libero"] or not rr["act2"]) else "other")
        RD.loc[RD.position == pos, "pattern"] = pat
    RD.to_csv(res / "readings.csv", index=False)
    print(RD[["position", "stage", "auroc_sel", "delta", "delta_lo", "shuffled_p95_sel", "random_p95_modal_layer", "readable",
              "unsafe_vs_odd", "uo_lo", "hazard_claim", "pattern"]].round(3).to_string(index=False))
ladder.append_run_meta(cfg, "09_controls", {"ran": sorted(want), "solver_control1": SOLVER, "wall_s": round(time.time() - t0, 1)})
print(f"done {time.time() - t0:.0f}s")
