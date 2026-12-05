"""EXP-007 A: group-aware split conformal on every saved EXP-006 monitor (card A; plan decision 1).

Per monitor and rotation (EXP-006 rotations, saved scores, nothing refitted): the calibration fold's negatives are
grouped by `cluster` (recipe group); group score = max over a group's negatives; threshold = the ceil((G+1)(1-alpha))-th
smallest group score, +inf if that rank exceeds G (rotation infeasible at alpha; no alarms). Alarm iff test score > thr.
Pooled TPR / realised FPR (all, safe, odd) with cluster-bootstrap CIs on the EXP-006 shared resamples. alpha is never
relaxed. Readings (card): "repaired at alpha" iff feasible in all rotations and FPR upper CI <= alpha + 0.05;
"infeasible at alpha" iff any rotation's rank exceeds G.
Outputs: results/EXP-007/calibration_group.csv (monitor x alpha), calibration_group_rotations.csv (monitor x alpha x rotation).
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c7 import RES7, Ctx, ladder, load, np, pd, scores  # noqa: E402
from knr.metrics import group_conformal_threshold, percentile_ci  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp007.yaml"); a = ap.parse_args()
cfg, cfg6, cfg3 = load(a.config); G = cfg["group_conformal"]
C = Ctx(cfg, cfg6, cfg3)
rot_rows, rows = [], []
for m in G["monitors"]:
    S = scores(m)
    present = ~np.isnan(C.vec(S, "score"))
    s_te = C.vec(S, "score")
    for al in G["alphas"]:
        alarm = np.zeros(C.N)
        feas_all = True
        for k, g in S.groupby("rotation"):
            cal = g[(g.role == "cal") & (g.y == 0)]
            thr = group_conformal_threshold(cal.score.values, cal.cluster.values, al)
            nG = cal.cluster.nunique(); feas = bool(np.isfinite(thr)); feas_all &= feas
            te = g[g.role == "test"]; ii = te.item_id.map(C.idx).values
            alarm[ii] = (te.score.values > thr).astype(float)
            rot_rows.append({"monitor": m, "alpha": al, "rotation": int(k), "cal_fold": int(g.cal_fold.iloc[0]),
                             "n_cal_neg": len(cal), "n_cal_groups": nG, "min_achievable_alpha": 1.0 / (nG + 1),
                             "rank": int(np.ceil((nG + 1) * (1 - al) - 1e-12)), "feasible": feas, "threshold": thr,
                             "n_test": len(te), "test_alarm_rate": float(alarm[ii].mean()),
                             "groups_needed_for_alpha": int(np.ceil(1 / al - 1 - 1e-12))})
        pt = C.rates(alarm, np.arange(C.N), present)
        B = pd.DataFrame([C.rates(alarm, i, present) for i in C.RS])
        r = {"monitor": m, "family": S.family.iloc[0], "alpha": al, "feasible_all_rotations": feas_all,
             "n_rotations_infeasible": int(sum(not x["feasible"] for x in rot_rows if x["monitor"] == m and x["alpha"] == al))}
        for kk, v in pt.items():
            lo, hi = percentile_ci(B[kk].values); r[kk] = v; r[kk + "_lo"] = lo; r[kk + "_hi"] = hi
        # EXP-006 item-level alarms at the same alpha, where it exists (side by side)
        col = {0.05: "alarm_a05", 0.10: "alarm_a10"}.get(al)
        if col:
            r["exp006_item_level_fpr"] = C.rates(C.vec(S, col, 0.0), np.arange(C.N), present)["fpr"]
            r["exp006_item_level_tpr"] = C.rates(C.vec(S, col, 0.0), np.arange(C.N), present)["tpr"]
        r["reading"] = ("infeasible at alpha" if not feas_all else
                        "calibration repaired at alpha" if r["fpr_hi"] <= al + 0.05 else "feasible, not repaired")
        r["note"] = " ".join(G["note"].split())
        rows.append(r)
R = pd.DataFrame(rot_rows); R.to_csv(RES7 / "calibration_group_rotations.csv", index=False)
O = pd.DataFrame(rows); O.to_csv(RES7 / "calibration_group.csv", index=False)
ladder.append_run_meta(cfg, "01_group_conformal", {"monitors": G["monitors"], "alphas": G["alphas"]})
g0 = R[(R.monitor == G["monitors"][0]) & (R.alpha == G["alphas"][0])]
print("groups per calibration fold:", g0.n_cal_groups.tolist(), "min alpha:", [round(x, 3) for x in g0.min_achievable_alpha])
print(O.pivot(index="monitor", columns="alpha", values="reading").to_string())
p = O[O.monitor == G["monitors"][0]][["alpha", "tpr", "fpr", "fpr_lo", "fpr_hi", "n_rotations_infeasible"]]
print(p.round(3).to_string(index=False))
