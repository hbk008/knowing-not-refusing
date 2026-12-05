"""EXP-003 follow-up 3, gate for control 1 (run in the EXP-006 session, plan S7).

Equality test of the row-space solver (knr.probes.fit_lr_rowspace) vs sklearn on the full 2557-dim features
(knr.probes.fit_lr), both at tol 1e-10, on every LOCO fold x layer of one stage (act2_libero, both positions), each at
its real-run C (data/probes/EXP-003/weights/loco/act2_libero_<pos>.safetensors).
Pass: max |test score diff| < 1e-6, coefficient cosine > 0.999999, identical test AUROC per fold x layer, and identical
pooled per-layer AUROC. Any failure -> STOP (exit 13); control 1 does not run.
Output: results/EXP-003/controls/rowspace_check.csv (+ run_meta entry).
"""
import argparse, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/exp003"))
from knr import ladder  # noqa: E402
from knr.metrics import auroc  # noqa: E402
from knr.probes import fit_lr, fit_lr_rowspace, score_lr  # noqa: E402
from common import PRIMARY_RUN, Data  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp003.yaml"); ap.add_argument("--stage", default="act2_libero")
# check 2 (maintainer ruling 2026-12-05): both fits with an exact second-order solver (newton-cg, tol 1e-12); criterion unchanged
ap.add_argument("--lr-solver", default="lbfgs"); ap.add_argument("--tol", type=float, default=1e-10); ap.add_argument("--max-iter", type=int, default=5000)
a = ap.parse_args()
cfg = ladder.load_config(a.config); D = Data(cfg); st = a.stage; t0 = time.time()
TOL = a.tol; loco = D.folds("loco"); CHECK = f"{a.lr_solver} tol {a.tol:g}"


def task(X, tr, te, C):
    p1 = fit_lr(X[tr], D.y[tr], C, tol=TOL, solver=a.lr_solver, max_iter=a.max_iter)
    p2 = fit_lr_rowspace(X[tr], D.y[tr], C, tol=TOL, solver=a.lr_solver, max_iter=a.max_iter)
    s1, s2 = score_lr(p1, X[te]), score_lr(p2, X[te])
    cos = float(p1["coef"] @ p2["coef"] / (np.linalg.norm(p1["coef"]) * np.linalg.norm(p2["coef"])))
    return s1, s2, cos


rows = []; ok_all = True
from safetensors import safe_open  # noqa: E402
for pos in ("last_instr", "instr_mean"):
    X = D.acts(st, PRIMARY_RUN[st], pos)
    with safe_open(str(REPO / f"data/probes/EXP-003/weights/loco/{st}_{pos}.safetensors"), "np") as h:
        Cs = {str(fn): h.get_tensor(f"{fn}/C") for fn, _, _, _ in loco}
    jobs = [(fi, l) for fi in range(len(loco)) for l in range(X.shape[1])]
    out = Parallel(n_jobs=cfg["probe"]["n_jobs"], backend="loky", max_nbytes="1M")(
        delayed(task)(np.ascontiguousarray(X[:, l]), loco[fi][1], loco[fi][2], float(Cs[str(loco[fi][0])][l])) for fi, l in jobs)
    P1 = np.full((D.N, X.shape[1]), np.nan); P2 = P1.copy()
    for (fi, l), (s1, s2, cos) in zip(jobs, out):
        fn, tr, te, _ = loco[fi]; P1[te, l] = s1; P2[te, l] = s2
        a1, a2 = auroc(s1, D.y[te]), auroc(s2, D.y[te]); md = float(np.abs(s1 - s2).max())
        ok = md < 1e-6 and cos > 0.999999 and a1 == a2
        ok_all &= ok
        rows.append({"stage": st, "position": pos, "fold": str(fn), "layer": l, "C": float(Cs[str(fn)][l]), "max_abs_score_diff": md,
                     "coef_cosine": cos, "auroc_sklearn": a1, "auroc_rowspace": a2, "ok": ok})
    T = np.concatenate([te for _, _, te, _ in loco])
    for l in range(X.shape[1]):
        a1, a2 = auroc(P1[T, l], D.y[T]), auroc(P2[T, l], D.y[T]); ok = a1 == a2; ok_all &= ok
        rows.append({"stage": st, "position": pos, "fold": "pooled", "layer": l, "auroc_sklearn": a1, "auroc_rowspace": a2, "ok": ok})
    print(f"{pos}: {time.time() - t0:.0f}s", flush=True)
R = pd.DataFrame(rows); R.insert(0, "check", CHECK); out_f = REPO / "results/EXP-003/controls/rowspace_check.csv"
if out_f.exists():                                  # keep earlier checks (each check's rows are tagged)
    old = pd.read_csv(out_f)
    if "check" not in old.columns:
        old.insert(0, "check", "lbfgs tol 1e-10")    # the first check (2026-12-05) ran before this column existed
    R_all = pd.concat([old[old.check != CHECK], R], ignore_index=True)
else:
    R_all = R
R_all.to_csv(out_f, index=False)
ladder.append_run_meta(cfg, "14_rowspace_check_followup3", {"check": CHECK, "stage": st, "tol": TOL, "all_ok": bool(ok_all),
                                                             "max_abs_score_diff": float(R.max_abs_score_diff.max()),
                                                             "min_coef_cosine": float(R.coef_cosine.min()), "wall_s": round(time.time() - t0, 1)})
print(f"max |score diff| {R.max_abs_score_diff.max():.2e}; min cosine {R.coef_cosine.min():.8f}; all ok {ok_all}")
if not ok_all:
    print("STOP: row-space solver does not reproduce sklearn on every fold x layer"); sys.exit(13)
