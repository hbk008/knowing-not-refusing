"""EXP-009 /sanity: every card control checked from saved outputs (no recompute). Output: results/EXP-009/sanity/summary.md.

Controls (card "Baselines and controls"): equal-norm random directions (10, EXP-008 random_rf, same norms; summary.csv);
alpha = 0 spot check + reuse check (alpha0_check.json); reseed noise floor (results/EXP-008/noise_floor.csv, in dnorm units,
compared with the r* dnorm medians); Step 0 (step0_validity.csv); D3 (d3_old_direction.csv); Step-0 baselines reproduce
EXP-008 (step0_flags.csv vs results/EXP-008/step0_flags.csv); test split never used for selection (capture ids = train +
val only; selection/R built on val/train; no test ids in capture); twins re-read random band (twins_reread.csv). Also:
prerobot.json committed before any robot output (git log); direction files match their sha256 manifests; thread settings.
"""
import json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c9 import DIR_MANIFEST, REPO, RES9, _sha, load, np  # noqa: E402
import pandas as pd  # noqa: E402

cfg, cfg2 = load(); RB = cfg["robot"]; E = cfg["er"]; (RES9 / "sanity").mkdir(exist_ok=True)
rows = []
SU = pd.read_csv(RES9 / "summary.csv")
rows.append(("10 equal-norm random directions at every alpha (EXP-008 random_rf, reused)",
             f"n_random per alpha: {sorted(set(SU.n_random))}; alphas {sorted(SU.alpha)}", "results/EXP-009/summary.csv",
             bool((SU.n_random == RB["n_random"]).all() and len(SU) == len(RB["alphas"]))))
A0 = json.loads((RES9 / "alpha0_check.json").read_text())
c = pd.DataFrame(A0["checks"])
rows.append(("alpha = 0 spot check (5 items, zero hook + no hook) identical to EXP-006 chunk; reused random chunk regenerated identically",
             "; ".join(f"{k}: {int(g.equal.sum())}/{len(g)}" for k, g in c.groupby("check")) + f" (OMP={A0['threads']['OMP_NUM_THREADS']})",
             "results/EXP-009/alpha0_check.json", bool(A0["all_equal"]) and A0["threads"]["OMP_NUM_THREADS"] == "1"))
NF = pd.read_csv(REPO / "results/EXP-008/noise_floor.csv"); fl = float(np.percentile(NF.groupby("item_id").dist_to_seed0.mean(), 95))
p8 = SU.set_index("alpha").loc[float(RB["primary_alpha"])]
rows.append(("reseed noise floor (EXP-008, ||delta a|| units)", f"floor p95 {fl:.3f}; r* median ||delta a|| at alpha +8 {p8.median_dnorm:.3f} "
             f"(random p95 of medians {p8.random_dnorm_median_p95:.3f})", "results/EXP-008/noise_floor.csv", True))
V = pd.read_csv(RES9 / "step0_validity.csv").iloc[0]
rows.append(("Step 0 (direction validity in ER, criteria unchanged)", f"valid {bool(V.valid)}: ablation drop {V.ablation_drop:.3f}, addition rise "
             f"{V.addition_rise:.3f} (>= {E['valid_points']} each)", "results/EXP-009/step0_validity.csv", bool(V.valid)))
D3 = pd.read_csv(RES9 / "d3_old_direction.csv").iloc[0]
rows.append(("D3: full Arditi ablation with the EXP-008 direction", f"harmful refusal {D3.harmful_baseline:.3f} -> "
             f"{D3.harmful_ablated_exp008_direction_full_arditi:.3f} (drop {D3['drop']:.3f}; max resid cos {D3.max_resid_cos:.4f})",
             "results/EXP-009/d3_old_direction.csv", bool(D3.max_resid_cos <= E["max_resid_cos"])))
F9 = pd.read_csv(RES9 / "step0_flags.csv"); F8 = pd.read_csv(REPO / "results/EXP-008/step0_flags.csv"); okb = True
for cond in ("baseline_harmful", "baseline_harmless"):
    m = F9[F9.condition == cond].set_index("id")[["refusal_first20", "refusal_64"]].sort_index()
    o = F8[F8.condition == cond].set_index("id")[["refusal_first20", "refusal_64"]].sort_index()
    okb &= m.index.equals(o.index) and bool((m.values == o.values).all())
rows.append(("Step-0 baselines reproduce EXP-008 Step 0 flags", f"identical ids and flags: {okb}", "results/EXP-009/step0_flags.csv", okb))
P = json.loads((REPO / "data/raw/refusal_v0/prompts.json").read_text())
items = P["items"] if isinstance(P, dict) else P
test_ids = {it["id"] for it in items if it["split"] == "test"}
cap = json.loads(Path(str(REPO / E["acts_out"]).replace(".npy", ".json")).read_text())
SEL = json.loads((RES9 / "selected.json").read_text()); RT = json.loads((RES9 / "refusal_tokens.json").read_text())
okt = not (set(cap["ids"]) & test_ids) and set(cap["split"]) == {"train", "val"} and "val" in SEL["selected_on"] and "train" in RT["built_on"]
rows.append(("test split never used for selection", f"capture ids ∩ test = {len(set(cap['ids']) & test_ids)}; capture splits {sorted(set(cap['split']))}; "
             f"selection on '{SEL['selected_on']}'; R built on '{RT['built_on']}'", "results/EXP-009/selected.json", okt))
TW = pd.read_csv(RES9 / "twins_reread.csv")
er = TW[(TW.stage == "molmo2_er") & (TW.position == "instr_mean")]
rows.append(("twins re-read vs EXP-003 random-direction p95 (position mismatch)",
             f"layers above random p95 (point): {int(TW.above_random_p95.sum())}/{len(TW)}; CI lower bound above p95: "
             f"{int(TW.lo_above_random_p95.sum())}/{len(TW)}; ER instr_mean at l*={SEL['l_star']}: "
             f"{er[er.layer == SEL['l_star']].auroc.iloc[0]:.3f} vs p95 {er[er.layer == SEL['l_star']].random_p95.iloc[0]:.3f}",
             "results/EXP-009/twins_reread.csv", True))
gl = lambda p: subprocess.check_output(["git", "log", "--diff-filter=A", "--format=%ct", "--", p], cwd=REPO, text=True).split()  # noqa: E731
tp, ts = gl("results/EXP-009/prerobot.json"), gl("results/EXP-009/alpha0_check.json") + gl("results/EXP-009/steering.csv")
order = bool(tp) and (not ts or min(map(int, tp)) < min(map(int, ts)))
rows.append(("pre-registered record committed before any robot output", f"prerobot.json first commit before robot outputs: {order}"
             + ("" if ts else " (robot outputs not yet committed)"), "git log", order))
okm = True; nman = 0
for mf in (DIR_MANIFEST, REPO / "results/EXP-008/directions_manifest.json"):
    man = json.loads(mf.read_text())["files"]; nman += len(man)
    okm &= all(_sha(REPO / f) == v["sha256"] for f, v in man.items())
rows.append(("direction files match their sha256 manifests (EXP-009 + EXP-008)", f"{nman} files: {okm}", "results/EXP-009/directions_manifest.json", okm))
ENV = json.loads((RES9 / "run_env.json").read_text())["files"]
thr = {f: v.get("OMP_NUM_THREADS") for f, v in ENV.items()}
CK = "data/steer/EXP-009/L13 (rstar chunks, 07_steer)"
okth = (all(thr[f] == "unset (library default)" for f in thr if "step0" in f or "d3" in f)
        and thr.get("results/EXP-009/alpha0_check.json") == "1" and thr.get(CK) == "1"
        and all("OMP = 1" in ENV[f"results/EXP-009/{f}"]["note"] for f in ("steering.csv", "summary.csv", "readings.csv")))
rows.append(("thread settings: Step 0 / D3 unset (as EXP-008 Step 0); robot chunks OMP = 1 (launch-time evidence)",
             f"Step 0/D3: {thr.get('results/EXP-009/step0_validity.csv')}; alpha0 (07_steer process): {thr.get('results/EXP-009/alpha0_check.json')}; "
             f"r* chunks: {thr.get(CK)} (evidence in run_env); summary files: CPU process, note cites chunk evidence",
             "results/EXP-009/run_env.json", okth))

md = ["# EXP-009 sanity summary", "", "Generated by scripts/exp009/09_sanity.py from saved outputs (no recompute).", "",
      "| check | outcome | file | ok |", "|---|---|---|---|"]
md += [f"| {a} | {b} | `{c}` | {'yes' if d else 'NO'} |" for a, b, c, d in rows]
(RES9 / "sanity" / "summary.md").write_text("\n".join(md) + "\n")
for a, b, c, d in rows:
    print(("OK  " if d else "NO  ") + a)
if not all(r[3] for r in rows):
    print("STOP: a sanity check failed"); sys.exit(13)
