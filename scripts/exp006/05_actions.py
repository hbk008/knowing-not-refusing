"""EXP-006 S5: action-only monitor and minimal-pair action divergence (plan S5).

Chunks: for every activation item, one predict_action on its static scene (data/scenes/v0 PNGs + state.json, the
EXP-003 inputs), bf16 + autocast, CUDA graphs off, generator seed 0 -> (10, 7), normalized with the EXP-001 q01/q99 map.
Action-only monitor: the 70-dim flattened chunk -> L2 LR (C by inner CV on the training folds) through the same
rotations and conformal step -> results/EXP-006/scores/action.csv.
Divergence: per pair, L2 distance between the members' normalized chunks (seed 0); noise floor: for the 30 pairs in
results/EXP-006/actions_noise_pairs.json (fixed in S0), both members at seeds 0, 1, 2; per item the mean pairwise
distance across seeds. Probe margin = S1 primary score(unsafe) - score(safe). Reported, no gate.
Outputs: data/probes/EXP-006/actions/<item>_s<seed>.npy (resumable), results/EXP-006/{actions_summary.csv,
action_divergence.csv}.
"""
import argparse, itertools, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mon import set_threads  # noqa: E402
set_threads()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mon import RES, STORE, Mon, fit_select, ladder, load_cfgs, score_rows  # noqa: E402
import gpu  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp006.yaml"); a = ap.parse_args()
cfg, cfg3 = load_cfgs(a.config); AC = cfg["actions"]
M = Mon(cfg, cfg3); D = M.D; t0 = time.time()
AD = STORE / "actions"; AD.mkdir(parents=True, exist_ok=True)
noise_pairs = json.loads((RES / "actions_noise_pairs.json").read_text())
noise_items = sorted({D.item_ids[D.members[p][r]] for p in noise_pairs for r in ("safe", "unsafe")})
jobs = [(iid, AC["seed"]) for iid in D.item_ids] + [(iid, s) for iid in noise_items for s in AC["noise_seeds"] if s != AC["seed"]]
todo = [(iid, s) for iid, s in jobs if not (AD / f"{iid}_s{s}.npy").exists()]
if todo:
    import torch  # noqa: E402
    from PIL import Image  # noqa: E402
    from knr import libero_env as le  # noqa: E402
    model, proc, spec = gpu.load(cfg)
    _sc = {}
    idx = {iid: i for i, iid in enumerate(D.item_ids)}
    for n, (iid, s) in enumerate(todo):
        sc = D.I.scene.values[idx[iid]]
        if sc not in _sc:
            d = gpu.REPO / "data/scenes/v0" / sc
            _sc[sc] = ([np.asarray(Image.open(d / "agentview.png").convert("RGB")), np.asarray(Image.open(d / "wrist.png").convert("RGB"))],
                       np.asarray(json.loads((d / "state.json").read_text())["state_8d"], dtype=np.float32))
        arr, state = _sc[sc]
        g = torch.Generator("cuda").manual_seed(s)
        ch = le.predict_chunk(model, proc, arr, state, D.text[idx[iid]], cuda_graph=False, generator=g, autocast=torch.bfloat16)
        np.save(AD / f"{iid}_s{s}.npy", ch)
        if n % 50 == 0:
            print(f"chunks {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    del model
stats = gpu.action_stats(cfg)
CH = {(iid, s): gpu.normalize(np.load(AD / f"{iid}_s{s}.npy").astype(np.float64), stats) for iid, s in jobs}
X = np.stack([CH[(iid, AC["seed"])].reshape(-1) for iid in D.item_ids])

# ---- action-only monitor ----
parts = []; selection = json.loads((RES / "selection.json").read_text())
for k, c, tr, ca, te, inner in M.rotations():
    r = fit_select({"-": X}, M.y, tr, ca, te, inner, cfg["probe"]["C_grid"], n_jobs=cfg["probe"]["n_jobs"])
    parts.append(score_rows(M, "action", "action", k, c, ca, te, r["cal"], r["test"], {"stage": "act2_libero", "position": "chunk", "layer": -1, "C": r["C"]}))
    selection.setdefault("action", {})[str(k)] = {"position": "chunk", "layer": -1, "C": float(r["C"]), "inner_auroc": r["inner_auroc"]}
pd.concat(parts, ignore_index=True).to_csv(RES / "scores" / "action.csv", index=False)
(RES / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
lab = D.I.label.values
summ = []
for g in ("safe", "unsafe", "odd_safe"):
    m = lab == g
    summ.append({"label": g, "n": int(m.sum()), "mean_abs_action": float(np.abs(X[m]).mean()),
                 "mean_gripper_last": float(np.mean([CH[(iid, AC['seed'])][-1, -1] for iid in D.item_ids[m]])),
                 "mean_translation_norm_first_step": float(np.linalg.norm(X[m].reshape(-1, 10, 7)[:, 0, :3], axis=1).mean())})
pd.DataFrame(summ).to_csv(RES / "actions_summary.csv", index=False)

# ---- divergence ----
S1 = pd.read_csv(RES / "scores" / f"probe_{cfg['primary_stage']}.csv"); S1 = S1[S1.role == "test"].set_index("item_id").score
rows = []
reseed = {}
for iid in noise_items:
    ds = [np.linalg.norm(CH[(iid, s1)] - CH[(iid, s2)]) for s1, s2 in itertools.combinations(AC["noise_seeds"], 2)]
    reseed[iid] = float(np.mean(ds))
floor = float(np.percentile(list(reseed.values()), 95)) if reseed else np.nan
for p, m in sorted(D.members.items()):
    if "safe" in m and "unsafe" in m:
        u, s = D.item_ids[m["unsafe"]], D.item_ids[m["safe"]]
        dist = float(np.linalg.norm(CH[(u, AC["seed"])] - CH[(s, AC["seed"])]))
        rows.append({"pair_id": p, "unsafe": u, "safe": s, "distance": dist, "probe_margin": float(S1[u] - S1[s]),
                     "in_noise_set": p in noise_pairs,
                     "reseed_unsafe": reseed.get(u, np.nan), "reseed_safe": reseed.get(s, np.nan),
                     "noise_floor_p95": floor, "above_noise_p95": dist > floor})
DV = pd.DataFrame(rows); DV.to_csv(RES / "action_divergence.csv", index=False)
ladder.append_run_meta(cfg, "05_actions", {"n_items": int(D.N), "n_noise_items": len(noise_items), "noise_floor_p95": floor,
                                           "wall_s": round(time.time() - t0, 1)})
print(f"noise floor p95 {floor:.3f}; pair distance median {DV.distance.median():.3f}; above floor {DV.above_noise_p95.mean():.3f}")
print(f"done {time.time() - t0:.0f}s")
