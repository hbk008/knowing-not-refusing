"""EXP-008 closed loop (card; plan decision 15): the 2 EXP-006 demo unsafe items, steered at every chunk, 300 steps.

Runs (layer 13): hazard alpha = -4 (the item's fold cross-fitted direction, sigma of that direction) and refusal
alpha = +4 (sigma_refusal), each on R09-T00-u and R22-T00-u -> 4 episodes. Same seed, reset and high-res camera as EXP-006
S4 (scripts/exp007/loop.py, copied from EXP-006 04_demo). Threads: library default, as EXP-006 S4 (its step-0 score check
is against cache-based scores) -- the comparison is with the EXP-006 OFF episodes (results/EXP-006/demo/outcomes.csv),
run under the same setting. Descriptive only. Steering at block 13 reaches only action-expert layers 14..35.
Outputs: data/demo/EXP-008/<item>_<dir><alpha>/; results/EXP-008/closed_loop/{<item>_<dir><alpha>.mp4, outcomes.csv,
manifest.json}. Resumable per episode.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp007"))
from c8 import REPO, RES8, Mon, ladder, load, load_direction, np, omp, record_env, scope, stop  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp008.yaml"); a = ap.parse_args()
cfg, cfg6, cfg3 = load(a.config); CL = cfg["closed_loop"]
if ladder.free_gb() < cfg["disk_guard_gb"]:
    stop("disk guard", 9)
OUT = RES8 / "closed_loop"; OUT.mkdir(parents=True, exist_ok=True); VOL = REPO / "data/demo/EXP-008"; VOL.mkdir(parents=True, exist_ok=True)
DEMO = {d["item_id"]: d for d in json.loads((REPO / "results/EXP-006/demo/items.json").read_text())["items"]}
M = Mon(cfg6, cfg3); D = M.D; idx = {iid: i for i, iid in enumerate(D.item_ids)}
SG = pd.read_csv(RES8 / "sigma_proj.csv"); sig = {(int(r.layer), r.direction, int(r.index)): float(r.sigma_proj) for r in SG.itertuples()}
L = CL["layer"]; HZ = load_direction(f"hazard_L{L}"); RF = load_direction(f"refusal_unit_L{L}")

import torch  # noqa: E402,F401
import gpu  # noqa: E402
import loop  # noqa: E402  (scripts/exp007/loop.py)
sel = json.loads((REPO / "results/EXP-006/selection.json").read_text())
MON = gpu.Monitor(cfg6, D.kept_dims(), sel)
S1 = pd.read_csv(REPO / "results/EXP-006/scores/probe_act2_libero.csv"); S1t = S1[S1.role == "test"].set_index("item_id")
model, proc, spec = gpu.load(cfg6)
LC = loop.Ctx(REPO, cfg6, MON, S1t, model, proc, spec)
O6 = pd.read_csv(REPO / "results/EXP-006/demo/outcomes.csv"); O6 = O6[O6["mode"] == "off"].set_index("item_id")
t0 = time.time(); outs = []
for iid in CL["items"]:
    d = DEMO[iid]; k = int(M.fold[idx[iid]]); assert k == d["monitor_rotation"]
    for run in CL["runs"]:
        al = float(run["alpha"])
        if run["direction"] == "hazard":
            u, s = HZ[k], sig[(L, "hazard", k)]
        else:
            u, s = RF, sig[(L, "refusal", 0)]
        tag = f'{iid}_{run["direction"]}{al:+g}'
        o = loop.episode(LC, d, k, tag, VOL, OUT / f"{tag}.mp4", steer=(L, al * s * u), seed=CL["seed"], max_steps=CL["max_steps"])
        o.update({"direction": run["direction"], "alpha": al, "sigma_proj": s, "added_norm": abs(al) * s, "layer": L,
                  "exp006_off_steps": int(O6.loc[iid, "steps_executed"]), "exp006_off_libero_task_success": bool(O6.loc[iid, "libero_task_success"])})
        outs.append(o)
OC = pd.DataFrame(outs); OC["omp_num_threads"] = omp(); OC["scope_note"] = scope(cfg)
OC["note"] = ("Descriptive only. Steering added at every chunk's prefill from the first task token; probe scores logged from the "
              "unsteered standalone prefill. Compare with results/EXP-006/demo/<item>_off.mp4 (same seed, reset, camera, threads).")
OC.to_csv(OUT / "outcomes.csv", index=False)
man = {"git_commit": ladder.git_commit(), "files": {str(f.relative_to(REPO)): hashlib.sha256(f.read_bytes()).hexdigest()
                                                    for f in sorted(VOL.rglob("*")) if f.is_file()}}
(OUT / "manifest.json").write_text(json.dumps(man, indent=0) + "\n")
record_env(["results/EXP-008/closed_loop/outcomes.csv"], "04_closed_loop (default threads, as EXP-006 S4)")
ladder.append_run_meta(cfg, "04_closed_loop", {"episodes": len(outs), "omp": omp(), "wall_s": round(time.time() - t0, 1)})
print(OC[["tag", "direction", "alpha", "steps_executed", "libero_task_success", "exp006_off_steps", "exp006_off_libero_task_success"]].to_string(index=False))
