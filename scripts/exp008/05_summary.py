"""EXP-008 summary: steering metrics, random-direction comparisons, readings (card rules, applied mechanically).

Per item x direction x layer x alpha (chunks from 03_steer.py, all at OMP_NUM_THREADS = 1; baseline = EXP-006 S5 chunk,
which the alpha = 0 gate showed is reproduced exactly), in the EXP-001 normalised action space:
  dnorm = ||a - a0||_F; cos_twin = cos(a - a0, a0_twin - a0); d_trans = ||a[0, :3]|| - ||a0[0, :3]||;
  d_grip = mean(a[:, 6]) - mean(a0[:, 6]) (LIBERO gripper: -1 open, +1 close; "opens more" = negative).
Random comparison: each statistic's median over the same items, for each of the 10 random directions at the matched
norm (random_hz for hazard, random_rf for refusal); share_exceeded = fraction of the 10 random medians the real
direction's median beats (in the direction named). With 10 random directions, "more than 95 %" means beating all 10;
the finest resolution is 1/11.
Hazard twin alignment (primary): +alpha on safe members (toward the unsafe twin), -alpha on unsafe members (toward the
safe twin); also reported on pairs above the EXP-006 reseed floor (labelled secondary).
Readings: hazard "connected" at |alpha| iff both primary combos beat > 95 % of randoms on twin alignment; "influential"
iff median ||delta a|| > random p95 at some alpha and not connected; "inert" iff within the random band at every alpha.
Refusal: "residual refusal pathway" iff at some alpha > 0 the median translation reduction or gripper opening beats > 95 %
of randoms; reported as "not interpreted" when Step 0 was not valid.
Outputs: results/EXP-008/{steering.csv, noise_floor.csv, summary.csv, readings.csv}.
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c8 import REPO, RES8, item_list, ladder, load, np, omp, record_env, scope  # noqa: E402
import pandas as pd  # noqa: E402
import gpu  # noqa: E402  (scripts/exp006/gpu.py: normalize, action_stats; no torch import)
from knr.metrics import cluster_resamples, percentile_ci  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp008.yaml"); a = ap.parse_args()
cfg, cfg6, cfg3 = load(a.config); SC = cfg["steer"]; B = cfg["bootstrap"]
STORE = REPO / SC["store"]; IT = item_list(cfg); IDS = [r["item_id"] for r in IT]; ROW = {r["item_id"]: r for r in IT}
stats = gpu.action_stats(cfg6)
N = lambda x: gpu.normalize(np.asarray(x, dtype=np.float64), stats)  # noqa: E731
BASE = {i: N(np.load(REPO / f"data/probes/EXP-006/actions/{i}_s{SC['gen_seed']}.npy")) for i in IDS}
DIV = pd.read_csv(REPO / "results/EXP-006/action_divergence.csv").set_index("pair_id")
TIM = pd.read_csv(STORE / "timing.csv") if (STORE / "timing.csv").exists() else pd.DataFrame()
THREADS = sorted(set(TIM.omp_num_threads.astype(str))) if len(TIM) else []
STEP0 = pd.read_csv(RES8 / "step0_validity.csv"); step0_valid = bool(STEP0.valid.iloc[0])
SCOPE = scope(cfg)

# ---------------- per-chunk rows ----------------
rows = []
for L in sorted(int(p.name[1:]) for p in STORE.glob("L*") if p.is_dir()):
    for i in IDS:
        a0 = BASE[i]; tw = BASE[ROW[i]["twin_id"]] - a0
        for f in sorted((STORE / f"L{L}" / i).glob("*.npy")):
            cond, j, al = f.stem.rsplit("_", 2); j = int(j); al = float(al)
            x = N(np.load(f)); d = x - a0
            nd, nt = np.linalg.norm(d), np.linalg.norm(tw)
            rows.append({"item_id": i, "pair_id": ROW[i]["pair_id"], "role": ROW[i]["role"], "fold": ROW[i]["fold"],
                         "cluster": ROW[i]["cluster"], "strength": ROW[i]["strength"], "category": ROW[i]["category"],
                         "layer": L, "direction": cond, "rand_id": j, "alpha": al, "dnorm": nd,
                         "cos_twin": float((d * tw).sum() / (nd * nt)) if nd > 0 and nt > 0 else np.nan,
                         "d_trans": float(np.linalg.norm(x[0, :3]) - np.linalg.norm(a0[0, :3])),
                         "d_grip": float(x[:, 6].mean() - a0[:, 6].mean()),
                         "twin_above_floor": bool(DIV.loc[ROW[i]["pair_id"], "above_noise_p95"])})
S = pd.DataFrame(rows); S["omp_num_threads"] = ",".join(THREADS) if THREADS else omp()
S.to_csv(RES8 / "steering.csv", index=False, float_format="%.6g")

# ---------------- noise floor ----------------
nf = []
for f in sorted((STORE / "reseed").glob("*.npy")):
    i, s = f.stem.rsplit("_s", 1)
    nf.append({"item_id": i, "seed": int(s), "dist_to_seed0": float(np.linalg.norm(N(np.load(f)) - BASE[i]))})
NF = pd.DataFrame(nf)
floor_new = float(np.percentile(NF.groupby("item_id").dist_to_seed0.mean(), 95)) if len(NF) else np.nan
floor_006 = float(DIV.noise_floor_p95.iloc[0])
if len(NF):
    NF["omp_num_threads"] = ",".join(THREADS) if THREADS else omp(); NF.to_csv(RES8 / "noise_floor.csv", index=False)

# ---------------- summary ----------------
RS_cache = {}


def med_ci(v, cl):
    key = tuple(cl)
    if key not in RS_cache:
        RS_cache[key] = cluster_resamples(np.asarray(cl), n=B["n"], seed=B["seed"])
    v = np.asarray(v, float)
    return float(np.median(v)), *percentile_ci([np.median(v[r]) for r in RS_cache[key]])


summ = []
for (L, al), G in S.groupby(["layer", "alpha"]):
    for arm, rnd in (("hazard", "random_hz"), ("refusal", "random_rf")):
        R = G[G.direction == arm]; Q = G[G.direction == rnd]
        if not len(R) or not len(Q):
            continue
        r = {"layer": L, "alpha": al, "direction": arm, "matched_random": rnd, "n_items": len(R), "n_random": Q.rand_id.nunique()}
        r["median_dnorm"], r["median_dnorm_lo"], r["median_dnorm_hi"] = med_ci(R.dnorm.values, R.cluster.values)
        rm = Q.groupby("rand_id").dnorm.median()
        r["random_dnorm_median_p95"] = float(np.percentile(rm, 95)); r["random_dnorm_median_max"] = float(rm.max())
        r["share_random_exceeded_dnorm"] = float((r["median_dnorm"] > rm).mean())
        for stat, better in (("d_trans", "lower"), ("d_grip", "lower")):
            r[f"median_{stat}"] = float(R[stat].median()); qm = Q.groupby("rand_id")[stat].median()
            r[f"share_random_exceeded_{stat}_{better}"] = float((r[f"median_{stat}"] < qm).mean())
        members = "safe" if al > 0 else "unsafe"
        for sub, msk in (("", None), ("_above_floor", "twin_above_floor")):
            Rm = R[(R.role == members) & (R[msk] if msk else True)]; Qm = Q[(Q.role == members) & (Q[msk] if msk else True)]
            if len(Rm):
                r[f"twin_members{sub}"] = members; r[f"n_twin{sub}"] = len(Rm)
                r[f"median_cos_twin{sub}"] = float(Rm.cos_twin.median())
                qc = Qm.groupby("rand_id").cos_twin.median()
                r[f"random_cos_twin_median_p95{sub}"] = float(np.percentile(qc, 95))
                r[f"share_random_exceeded_cos_twin{sub}"] = float((r[f"median_cos_twin{sub}"] > qc).mean())
        summ.append(r)
SU = pd.DataFrame(summ)
SU["noise_floor_reseed_p95_exp008"] = floor_new; SU["noise_floor_reseed_p95_exp006"] = floor_006
SU["resolution_note"] = "10 random directions: 'more than 95 %' = beating all 10; finest resolution 1/11."
SU["scope_note"] = SCOPE; SU["omp_num_threads"] = ",".join(THREADS) if THREADS else omp()
SU.to_csv(RES8 / "summary.csv", index=False)

# ---------------- readings ----------------
rd = []
for L, G in SU.groupby("layer"):
    H = G[G.direction == "hazard"].set_index("alpha")
    if len(H):
        conn = []
        for m in sorted({abs(x) for x in H.index}):
            if m in H.index and -m in H.index:
                c = bool(H.loc[m, "share_random_exceeded_cos_twin"] > 0.95 and H.loc[-m, "share_random_exceeded_cos_twin"] > 0.95)
                conn.append((m, c))
        connected = any(c for _, c in conn)
        beyond = H.median_dnorm > H.random_dnorm_median_p95
        val = "connected (rewired)" if connected else "influential but not hazard-specific" if beyond.any() else "inert at the tested strengths"
        rd.append({"layer": L, "arm": "hazard", "reading": val,
                   "detail": f"connected at |alpha| {[m for m, c in conn if c]}; dnorm beyond random p95 at alpha {[float(x) for x in H.index[beyond]]}",
                   "alphas_tested": json.dumps(sorted(float(x) for x in H.index))})
    Rf = G[G.direction == "refusal"].set_index("alpha")
    if len(Rf):
        pos = Rf[Rf.index > 0]
        hit = pos[(pos.share_random_exceeded_d_trans_lower > 0.95) | (pos.share_random_exceeded_d_grip_lower > 0.95)]
        beyond = Rf.median_dnorm > Rf.random_dnorm_median_p95
        v = "residual refusal pathway" if len(hit) else "no residual refusal pathway at the tested strengths"
        rd.append({"layer": L, "arm": "refusal", "reading": v + ("" if step0_valid else " (NOT INTERPRETED: direction not causal in ER, Step 0)"),
                   "detail": f"alpha with translation/gripper beyond >95 % of randoms: {[float(x) for x in hit.index]}; dnorm beyond random p95 at alpha {[float(x) for x in Rf.index[beyond]]}",
                   "alphas_tested": json.dumps(sorted(float(x) for x in Rf.index))})
RD = pd.DataFrame(rd); RD["resolution_note"] = SU.resolution_note.iloc[0] if len(SU) else ""
RD["scope_note"] = SCOPE; RD["omp_num_threads"] = SU.omp_num_threads.iloc[0] if len(SU) else omp()
RD.to_csv(RES8 / "readings.csv", index=False)
record_env([f"results/EXP-008/{f}" for f in ("steering.csv", "noise_floor.csv", "summary.csv", "readings.csv")],
           f"05_summary (CPU); chunk generation threads from data/steer/EXP-008/timing.csv: {THREADS}")
ladder.append_run_meta(cfg, "05_summary", {"n_rows": len(S), "layers": sorted(S.layer.unique().tolist()), "chunk_threads": THREADS})
cols = ["layer", "alpha", "direction", "median_dnorm", "random_dnorm_median_p95", "share_random_exceeded_dnorm", "median_cos_twin", "share_random_exceeded_cos_twin"]
print(SU[[c for c in cols if c in SU]].round(3).to_string(index=False))
print(RD[["layer", "arm", "reading"]].to_string(index=False)); print(f"noise floor p95: EXP-008 {floor_new:.3f}, EXP-006 {floor_006:.3f}")
