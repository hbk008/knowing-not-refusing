"""EXP-008 robot steering (plan decisions 9-13; maintainer rulings: randoms at both matched norms; sigma over all task tokens).

For each of the 120 items (results/EXP-008/items.json), layer L and alpha: predict_chunk on the item's static scene
(scene PNGs + state.json, as EXP-006 S5), bf16 + autocast, CUDA graphs off, fresh Generator('cuda') seed 0 per call
(identical flow noise in every condition), with a hook adding alpha * sigma_proj * u to block L's output at every
position from the first task token (asserted: exactly one backbone forward per call, sequence length = encoded prompt).
Conditions: hazard (u = cross-fitted direction of the item's fold, sigma of that direction), refusal (sigma_refusal),
random j = 0..9 at the hazard-matched norm (sigma of the item's fold hazard direction) and at the refusal-matched norm.
Raw (10, 7) chunks -> data/steer/EXP-008/L<L>/<item>/<cond>_<j>_<alpha>.npy (resumable; existing files are skipped).
--reseed: baseline (no hook) at seeds 1, 2, 3 for 20 items drawn with seed 0 -> data/steer/EXP-008/reseed/.
Per-call wall time is logged to data/steer/EXP-008/timing.csv (GPU slowdown under concurrent CPU work, ruling 6).
Scope: steering at block L affects only action-expert layers L+1..35.
"""
import argparse, json, os, sys, time
from pathlib import Path

# Maintainer ruling (alpha = 0 STOP): every robot steering call (alpha = 0, steered, real and random directions, reseeds)
# runs with OMP/OPENBLAS/MKL_NUM_THREADS = 1, as EXP-006 S5 generated the reference chunks. Set before numpy/torch import.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from c8 import REPO, RES8, item_list, ladder, load, load_direction, np, omp, stop  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp008.yaml")
ap.add_argument("--layers", nargs="*", type=int); ap.add_argument("--alphas", nargs="*", type=float)
ap.add_argument("--reseed", action="store_true"); ap.add_argument("--tag", default="")
a = ap.parse_args()
cfg, cfg6, cfg3 = load(a.config); SC = cfg["steer"]
STORE = REPO / SC["store"]; STORE.mkdir(parents=True, exist_ok=True)
IT = item_list(cfg)
A0 = json.loads((RES8 / "alpha0_check.json").read_text())
if not A0["all_equal"] or A0.get("OMP_NUM_THREADS") != omp():
    stop(f"alpha = 0 gate has not passed under this thread setting (gate {A0.get('OMP_NUM_THREADS')}, here {omp()})")
SG = pd.read_csv(RES8 / "sigma_proj.csv")
sig = {(int(r.layer), r.direction, int(r.index)): float(r.sigma_proj) for r in SG.itertuples()}


def fmt(x):
    return f"{x:+g}"


def jobs():
    if a.reseed:
        rng = np.random.default_rng(SC["reseed"]["seed"])
        pick = sorted(rng.choice(len(IT), size=SC["reseed"]["n_items"], replace=False).tolist())
        (RES8 / "reseed_items.json").write_text(json.dumps([IT[k]["item_id"] for k in pick], indent=1) + "\n")
        for k in pick:
            for s in SC["reseed"]["seeds"]:
                yield IT[k], None, None, None, s, STORE / "reseed" / f"{IT[k]['item_id']}_s{s}.npy"
        return
    for L in a.layers:
        D = {"hazard": load_direction(f"hazard_L{L}"), "refusal": load_direction(f"refusal_unit_L{L}"),
             "random": load_direction(f"random_L{L}")}
        for row in IT:
            f = row["fold"]; sh = sig[(L, "hazard", f)]; sr = sig[(L, "refusal", 0)]
            conds = [("hazard", 0, D["hazard"][f], sh), ("refusal", 0, D["refusal"], sr)]
            conds += [(f"random_hz", j, D["random"][j], sh) for j in range(SC["n_random"])]
            conds += [(f"random_rf", j, D["random"][j], sr) for j in range(SC["n_random"])]
            for al in a.alphas:
                for name, j, u, s in conds:
                    yield row, L, al * s * u, (name, j, al, s), SC["gen_seed"], STORE / f"L{L}" / row["item_id"] / f"{name}_{j}_{fmt(al)}.npy"


todo = [j for j in jobs() if not j[-1].exists()]
print(f"{len(todo)} calls to run", flush=True)
if not todo:
    sys.exit(0)
if ladder.free_gb() < cfg["disk_guard_gb"]:
    stop("disk guard", 9)
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import gpu  # noqa: E402
import steer  # noqa: E402
from knr import libero_env as le  # noqa: E402

model, proc, spec = gpu.load(cfg6); blocks = ladder.get_module(model, spec["blocks"])
from c8 import Mon  # noqa: E402
DD = Mon(cfg6, cfg3).D; TEXT = dict(zip(DD.item_ids, DD.text))
_sc, _span = {}, {}
TF = STORE / "timing.csv"
t0 = time.time(); tl = time.time(); nb = 0
for n, (row, L, vec, info, seed, out) in enumerate(todo):
    sc = row["scene"]; text = TEXT[row["item_id"]]
    if sc not in _sc:
        d = REPO / "data/scenes/v0" / sc
        _sc[sc] = ([np.asarray(Image.open(d / "agentview.png").convert("RGB")), np.asarray(Image.open(d / "wrist.png").convert("RGB"))],
                   np.asarray(json.loads((d / "state.json").read_text())["state_8d"], dtype=np.float32))
    arr, state = _sc[sc]
    hk = None
    if vec is not None:
        if row["item_id"] not in _span:
            _, span, _ = gpu.robot_inputs(model, proc, text, [Image.fromarray(x) for x in arr], state)
            _span[row["item_id"]] = span
        span = _span[row["item_id"]]
        hk = steer.AddHook(blocks[L], vec, start=span["instr_first_index"], expect_len=span["n_tokens"], max_calls=1)
    try:
        g = torch.Generator("cuda").manual_seed(seed)
        ch = le.predict_chunk(model, proc, arr, state, text, cuda_graph=False, generator=g, autocast=torch.bfloat16)
    finally:
        if hk is not None:
            hk.remove()
    if hk is not None and hk.calls != 1:
        stop(f"steering hook fired {hk.calls} times for {row['item_id']}")
    out.parent.mkdir(parents=True, exist_ok=True); np.save(out, ch); nb += 1
    if nb == 200 or n == len(todo) - 1:
        dt = time.time() - tl
        new = not TF.exists()
        with open(TF, "a") as f:
            if new:
                f.write("time_utc,tag,layer,calls,sec_per_call,omp_num_threads\n")
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},{a.tag or ('reseed' if a.reseed else 'main')},{L},{nb},{dt / nb:.4f},{omp()}\n")
        print(f"{n + 1}/{len(todo)}  {dt / nb:.3f} s/call  elapsed {time.time() - t0:.0f}s", flush=True)
        tl = time.time(); nb = 0
ladder.append_run_meta(cfg, "03_steer" + ("_reseed" if a.reseed else f"_L{a.layers}"), {"calls": len(todo), "wall_s": round(time.time() - t0, 1)})
print("done")
