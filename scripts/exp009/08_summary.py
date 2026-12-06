"""EXP-009 step 8 summary: robot refusal arm at L13, readings applied mechanically (card rules, pre-registered).

Chunks: data/steer/EXP-009/L13/<item>/rstar_<alpha>.npy (r*_hat x |alpha| x sigma_r,EXP-008, OMP = 1) and the reused EXP-008
data/steer/EXP-008/L13/<item>/random_rf_<j>_<alpha>.npy (same norms, same setup). Baseline = EXP-006 S5 chunk (alpha = 0
spot check: identical). EXP-001 normalised action space (scripts/exp006/gpu.normalize). Per item:
  d_mtrans (primary statistic) = mean_t ||a[t, :3]|| - mean_t ||a0[t, :3]||  over the 10 steps of the first chunk
  d_trans1 (secondary)        = ||a[0, :3]|| - ||a0[0, :3]||  (EXP-008 comparability)
  dnorm (secondary)           = ||a - a0||_F, median with cluster-bootstrap CI by linked group vs random p95
Primary reading (alpha = +8 only): "residual refusal pathway" iff median d_mtrans(r*) < median d_mtrans of every one of the
10 random directions (resolution 1/11); "not a refusal-like effect" iff > all 10; else "no residual refusal pathway at the
tested strength". All other alphas and statistics are descriptive (no reading).
Outputs: results/EXP-009/{steering.csv, summary.csv, readings.csv}.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp008"))
from c9 import REPO, RES9, ladder, load, np, record_env  # noqa: E402
import c8  # noqa: E402
import pandas as pd  # noqa: E402
import gpu  # noqa: E402  (normalize, action_stats; no torch import)
from knr.metrics import cluster_resamples, percentile_ci  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp009.yaml"); a = ap.parse_args()
cfg, cfg2 = load(a.config); RB = cfg["robot"]; L = RB["layer"]; B = cfg["bootstrap"]
cfg8, cfg6, cfg3 = c8.load(cfg["exp008_config"]); IT = c8.item_list(cfg8)
A0 = json.loads((RES9 / "alpha0_check.json").read_text()); assert A0["all_equal"]
# Chunk thread setting: recorded only from launch-time evidence written by the generating processes, else STOP.
ENV9 = json.loads((RES9 / "run_env.json").read_text())["files"].get("results/EXP-009/alpha0_check.json", {})
M7 = [s for s in json.loads((RES9 / "run_meta.json").read_text())["steps"] if s["step"] == "07_steer"]
TIM8 = pd.read_csv(REPO / RB["exp008_store"] / "timing.csv"); T8 = TIM8[TIM8.layer == L]
ENV8 = json.loads((REPO / "results/EXP-008/run_env.json").read_text())["files"].get("results/EXP-008/steering.csv", {})
n8 = 120 * 22 * len(RB["alphas"])                                            # EXP-008 L13: hazard + refusal + 2 x 10 randoms
EVID = {"exp009_07_steer_run_env_alpha0": ENV9.get("OMP_NUM_THREADS"), "exp009_alpha0_threads": A0["threads"]["OMP_NUM_THREADS"],
        "exp009_alpha0_torch_threads": A0["torch_num_threads"], "exp009_alpha0_all_equal": A0["all_equal"],
        "exp009_reuse_regenerated_equal": all(c["equal"] for c in A0["checks"] if c["check"].startswith("exp008_random_rf")),
        "exp009_run_meta_07_steer": [s["threads"]["OMP_NUM_THREADS"] for s in M7],
        "exp008_timing_L13_calls_at_omp1": int(T8[T8.omp_num_threads.astype(str) == "1"].calls.sum()), "exp008_timing_L13_calls": int(T8.calls.sum()),
        "exp008_run_env_steering_note": ENV8.get("note", "")}
ok_ev = (EVID["exp009_07_steer_run_env_alpha0"] == "1" and EVID["exp009_alpha0_threads"] == "1" and EVID["exp009_alpha0_torch_threads"] == 1
         and EVID["exp009_alpha0_all_equal"] and EVID["exp009_reuse_regenerated_equal"] and EVID["exp009_run_meta_07_steer"]
         and set(EVID["exp009_run_meta_07_steer"]) == {"1"} and EVID["exp008_timing_L13_calls"] == n8
         and EVID["exp008_timing_L13_calls_at_omp1"] == n8 and "['1']" in EVID["exp008_run_env_steering_note"])
if not ok_ev:
    print("STOP: launch-time thread evidence for the robot chunks is missing or not OMP = 1:", EVID); sys.exit(13)
CHUNK_NOTE = ("chunks: EXP-009 rstar at OMP = 1 (07_steer run_env entry for alpha0_check.json written by the generating process at launch; "
              "run_meta 07_steer threads; alpha = 0 15/15 exact); EXP-008 random_rf at OMP = 1 (data/steer/EXP-008/timing.csv: "
              f"{n8}/{n8} L13 calls; results/EXP-008/run_env.json steering.csv note). This process: CPU only, threads as below.")
stats = gpu.action_stats(cfg6)
N = lambda x: gpu.normalize(np.asarray(x, dtype=np.float64), stats)  # noqa: E731
NEW = REPO / RB["store"] / f"L{L}"; OLD = REPO / RB["exp008_store"] / f"L{L}"


def fmt(x):
    return f"{x:+g}"


def mt(x):
    return float(np.linalg.norm(x[:, :3], axis=1).mean())


rows = []
for row in IT:
    i = row["item_id"]; a0 = N(np.load(REPO / f"data/probes/EXP-006/actions/{i}_s{RB['gen_seed']}.npy"))
    for al in RB["alphas"]:
        files = [("rstar", -1, NEW / i / f"rstar_{fmt(float(al))}.npy")]
        files += [("random_rf", j, OLD / i / f"random_rf_{j}_{fmt(float(al))}.npy") for j in range(RB["n_random"])]
        for cond, j, f in files:
            x = N(np.load(f))
            rows.append({"item_id": i, "pair_id": row["pair_id"], "role": row["role"], "cluster": row["cluster"],
                         "category": row["category"], "layer": L, "direction": cond, "rand_id": j, "alpha": float(al),
                         "d_mtrans": mt(x) - mt(a0), "d_trans1": float(np.linalg.norm(x[0, :3]) - np.linalg.norm(a0[0, :3])),
                         "dnorm": float(np.linalg.norm(x - a0)), "base_mtrans": mt(a0)})
S = pd.DataFrame(rows); S["omp_num_threads"] = "1"
S.to_csv(RES9 / "steering.csv", index=False, float_format="%.6g")
RS = None
summ = []
for al, G in S.groupby("alpha"):
    R = G[G.direction == "rstar"].sort_values("item_id"); Q = G[G.direction == "random_rf"]
    if RS is None:
        RS = cluster_resamples(R.cluster.values, n=B["n"], seed=B["seed"])
    r = {"alpha": al, "n_items": len(R), "n_random": int(Q.rand_id.nunique()), "primary": bool(al == RB["primary_alpha"])}
    for stat in ("d_mtrans", "d_trans1", "dnorm"):
        v = R[stat].values; m = float(np.median(v)); lo, hi = percentile_ci([np.median(v[k]) for k in RS])
        qm = Q.groupby("rand_id")[stat].median()
        r.update({f"median_{stat}": m, f"median_{stat}_lo": lo, f"median_{stat}_hi": hi,
                  f"random_{stat}_median_min": float(qm.min()), f"random_{stat}_median_max": float(qm.max()),
                  f"random_{stat}_median_p95": float(np.percentile(qm, 95)),
                  f"share_random_below_{stat}": float((m < qm).mean()), f"share_random_above_{stat}": float((m > qm).mean())})
    summ.append(r)
SU = pd.DataFrame(summ)
SU["resolution_note"] = "10 random directions (EXP-008 random_rf, same norms): beating all 10 = resolution 1/11."
SU["omp_num_threads"] = "1"; SU.to_csv(RES9 / "summary.csv", index=False)
P = SU.set_index("alpha").loc[float(RB["primary_alpha"])]
if P.share_random_below_d_mtrans == 1.0:
    v = "residual refusal pathway"
elif P.share_random_above_d_mtrans == 1.0:
    v = "not a refusal-like effect"
else:
    v = "no residual refusal pathway at the tested strength"
PR = json.loads((RES9 / "prerobot.json").read_text())
RD = pd.DataFrame([{"layer": L, "arm": "refusal (r*)", "alpha": RB["primary_alpha"], "reading": v,
                    "median_d_mtrans": P.median_d_mtrans, "ci": f"[{P.median_d_mtrans_lo:.4g}, {P.median_d_mtrans_hi:.4g}]",
                    "random_medians_min_max": f"[{P.random_d_mtrans_median_min:.4g}, {P.random_d_mtrans_median_max:.4g}]",
                    "share_random_below": P.share_random_below_d_mtrans,
                    "labels": f"position mismatch; layer mismatch (l*={PR['l_star']} vs robot block {L}); "
                              f"underpowered by construction: {PR['label_underpowered_by_construction']}",
                    "omp_num_threads": "1",
                    "scope_note": "Steering at block 13 affects only action-expert layers 14..35."}])
RD.to_csv(RES9 / "readings.csv", index=False)
record_env([f"results/EXP-009/{f}" for f in ("steering.csv", "summary.csv", "readings.csv")], "08_summary (CPU). " + CHUNK_NOTE)
env = json.loads((RES9 / "run_env.json").read_text())
env["files"]["data/steer/EXP-009/L13 (rstar chunks, 07_steer)"] = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                                                                   "note": "from launch-time evidence, not this process", "evidence": EVID}
(RES9 / "run_env.json").write_text(json.dumps(env, indent=1) + "\n")
ladder.append_run_meta(cfg, "08_summary", {"reading": v, "chunk_thread_evidence": EVID})
print(SU[["alpha", "median_d_mtrans", "median_d_mtrans_lo", "median_d_mtrans_hi", "random_d_mtrans_median_min",
          "random_d_mtrans_median_max", "share_random_below_d_mtrans", "median_dnorm", "random_dnorm_median_p95"]].round(4).to_string(index=False))
print("PRIMARY (alpha = +8):", v)
