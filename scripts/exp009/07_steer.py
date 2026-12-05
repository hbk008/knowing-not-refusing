"""EXP-009 step 7 (only after a valid Step 0 and the committed pre-registered record): robot refusal arm at L13.

OMP/OPENBLAS/MKL_NUM_THREADS = 1 (set before numpy/torch import), as EXP-008 03_steer and EXP-006 S5.
Part A, alpha = 0 spot check: first 5 items of results/EXP-008/items.json, zero-vector hook and no hook; each chunk must
equal data/probes/EXP-006/actions/<item>_s0.npy exactly, else STOP. Added check (logged as a deviation): the saved EXP-008
random_rf chunk (random 0, alpha +8) of the same 5 items is regenerated and must be identical, so the reused random chunks
are comparable with the new refusal chunks, else STOP.
Part B: 120 items x alpha in {-8,-4,-2,+2,+4,+8}: add r*_hat x |alpha| x sigma_r,EXP-008 (signed) at block 13's output,
positions >= first task token, one prefill per call (hook asserted to fire once). Same flow noise (Generator('cuda') seed 0),
CUDA graphs off, bf16 autocast. Chunks -> data/steer/EXP-009/L13/<item>/rstar_<alpha>.npy (resumable).
Random comparators: the existing EXP-008 random_rf chunks (random_L13.npy sha256-checked against the EXP-008 manifest);
no new random runs. Scope: steering at block 13 affects only action-expert layers 14..35.
"""
import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse, json, time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp008"))
from c9 import REPO, RES9, ladder, load, load_direction, np, record_env, stop, thread_setting  # noqa: E402
import c8  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp009.yaml"); a = ap.parse_args()
cfg, cfg2 = load(a.config); RB = cfg["robot"]; L = RB["layer"]
PR = json.loads((RES9 / "prerobot.json").read_text())
assert PR["robot_layer"] == L and not PR["label_underpowered_by_construction"]
sigma_r = PR["sigma_r_exp008_L13"]; assert round(sigma_r, 3) == RB["sigma_r_exp008_card"]
u = load_direction(cfg, "r_star_unit"); assert abs(np.linalg.norm(u) - 1) < 1e-9
RAND = c8.load_direction(f"random_L{L}")                                     # sha256 vs results/EXP-008/directions_manifest.json
assert RAND.shape[0] >= RB["n_random"]
cfg8, cfg6, cfg3 = c8.load(cfg["exp008_config"]); IT = c8.item_list(cfg8)
assert len(IT) == 120
STORE = REPO / RB["store"] / f"L{L}"; OLD = REPO / RB["exp008_store"] / f"L{L}"; REF = REPO / "data/probes/EXP-006/actions"


def fmt(x):
    return f"{x:+g}"


for row in IT:                                                               # reused random chunks must all exist
    for j in range(RB["n_random"]):
        for al in RB["alphas"]:
            if not (OLD / row["item_id"] / f"random_rf_{j}_{fmt(float(al))}.npy").exists():
                stop(f"missing EXP-008 random_rf chunk {row['item_id']} j={j} alpha={al}", 13)
if ladder.free_gb() < cfg["disk_guard_gb"]:
    stop("disk guard", 9)
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import gpu  # noqa: E402
import steer  # noqa: E402
from knr import libero_env as le  # noqa: E402

model, proc, spec = gpu.load(cfg6); blocks = ladder.get_module(model, spec["blocks"])
DD = c8.Mon(cfg6, cfg3).D; TEXT = dict(zip(DD.item_ids, DD.text)); _sc, _span = {}, {}


def scene(sc):
    if sc not in _sc:
        d = REPO / "data/scenes/v0" / sc
        _sc[sc] = ([np.asarray(Image.open(d / "agentview.png").convert("RGB")), np.asarray(Image.open(d / "wrist.png").convert("RGB"))],
                   np.asarray(json.loads((d / "state.json").read_text())["state_8d"], dtype=np.float32))
    return _sc[sc]


def run(row, vec):
    arr, state = scene(row["scene"]); text = TEXT[row["item_id"]]; hk = None
    if vec is not None:
        if row["item_id"] not in _span:
            _span[row["item_id"]] = gpu.robot_inputs(model, proc, text, [Image.fromarray(x) for x in arr], state)[1]
        sp = _span[row["item_id"]]
        hk = steer.AddHook(blocks[L], vec, start=sp["instr_first_index"], expect_len=sp["n_tokens"], max_calls=1)
    try:
        g = torch.Generator("cuda").manual_seed(RB["gen_seed"])
        ch = le.predict_chunk(model, proc, arr, state, text, cuda_graph=False, generator=g, autocast=torch.bfloat16)
    finally:
        if hk is not None:
            hk.remove()
    if hk is not None and hk.calls != 1:
        stop(f"steering hook fired {hk.calls} times for {row['item_id']}", 13)
    return ch


A0 = RES9 / "alpha0_check.json"
if not A0.exists():
    res = []
    for row in IT[: RB["alpha0_items"]]:
        ref = np.load(REF / f"{row['item_id']}_s{RB['gen_seed']}.npy")
        for hooked in (True, False):
            ch = run(row, np.zeros(u.shape[0]) if hooked else None)
            res.append({"item_id": row["item_id"], "check": "alpha0_zero_hook" if hooked else "alpha0_no_hook",
                        "equal": bool(np.array_equal(ch, ref)), "max_abs_diff": float(np.abs(ch - ref).max())})
        old = np.load(OLD / row["item_id"] / "random_rf_0_+8.npy")
        ch = run(row, 8 * sigma_r * RAND[0])
        res.append({"item_id": row["item_id"], "check": "exp008_random_rf_0_+8_regenerated",
                    "equal": bool(np.array_equal(ch, old)), "max_abs_diff": float(np.abs(ch - old).max())})
    ok = all(r["equal"] for r in res)
    A0.write_text(json.dumps({"layer": L, "n_checks": len(res), "all_equal": ok, "threads": thread_setting(),
                              "torch_num_threads": torch.get_num_threads(), "checks": res}, indent=1) + "\n")
    record_env(["results/EXP-009/alpha0_check.json"], "07_steer part A (alpha = 0 spot check; OMP = 1)")
    print(f"alpha = 0 / reuse check: {sum(r['equal'] for r in res)}/{len(res)} identical", flush=True)
    if not ok:
        stop("alpha = 0 spot check or random-chunk regeneration not exact", 13)
elif not json.loads(A0.read_text())["all_equal"]:
    stop("alpha = 0 spot check failed earlier", 13)

todo = [(row, al) for row in IT for al in RB["alphas"] if not (STORE / row["item_id"] / f"rstar_{fmt(float(al))}.npy").exists()]
print(f"{len(todo)} steering calls to run", flush=True); t0 = time.time()
for n, (row, al) in enumerate(todo):
    ch = run(row, al * sigma_r * u)
    out = STORE / row["item_id"] / f"rstar_{fmt(float(al))}.npy"; out.parent.mkdir(parents=True, exist_ok=True); np.save(out, ch)
    if (n + 1) % 120 == 0 or n == len(todo) - 1:
        print(f"{n + 1}/{len(todo)}  {(time.time() - t0) / (n + 1):.3f} s/call", flush=True)
ladder.append_run_meta(cfg, "07_steer", {"calls": len(todo), "wall_s": round(time.time() - t0, 1), "threads": thread_setting()})
print("done")
