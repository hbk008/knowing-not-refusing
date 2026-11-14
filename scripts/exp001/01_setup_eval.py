"""EXP-001 A: closed-loop LIBERO-Goal, 10 tasks x init states 0-2, fp32, CUDA graphs on (upstream).

Writes results/EXP-001/success.csv (resumable), videos (1 success + 1 failure per task), setup_gate.json.
"""
import argparse, csv, json, os, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder, libero_env as le  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
A = cfg["setup_eval"]
out = ladder.results_dir(cfg)
vid_git = out / "videos"; vid_vol = Path("/workspace/exp001_videos"); vid_git.mkdir(exist_ok=True); vid_vol.mkdir(exist_ok=True)
csv_path = out / "success.csv"
fields = ["task_id", "task", "init", "success", "steps", "policy_calls", "wall_s"]
done = set()
if csv_path.exists():
    with open(csv_path) as f:
        done = {(int(r["task_id"]), int(r["init"])) for r in csv.DictReader(f)}
else:
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()

import torch, imageio  # noqa: E401
assert ladder.free_gb() > cfg["disk_guard_gb"]
spec = cfg["models"]["act2_libero"]
model, _ = ladder.load_model("act2_libero", spec, dtype=getattr(torch, A["dtype"]), device=cfg["device"])
proc = ladder.load_processor(spec)
suite = le.get_suite(A["suite"])
langs = le.task_languages(suite)
assert langs == [cfg["listening"]["tasks"][i][0] for i in range(10)], "task list differs from plan"
saved = {}  # (task_id, success) -> path
for p in list(vid_git.glob("*.mp4")) + list(vid_vol.glob("*.mp4")):
    t, kind = p.stem.split("_")[1], p.stem.split("_")[2]
    saved[(int(t), kind == "success")] = p

for tid in range(suite.n_tasks):
    todo = [i for i in A["init_states"] if (tid, i) not in done]
    if not todo:
        continue
    env, task = le.make_env(suite, tid)
    states = le.init_states(suite, tid)
    for init in todo:
        t0 = time.time()
        r = le.run_episode(model, proc, env, states[init], task.language, A["max_steps"], cfg["seed"],
                           cuda_graph=A["enable_cuda_graph"], record=True)
        wall = time.time() - t0
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fields).writerow({"task_id": tid, "task": task.language, "init": init,
                                                "success": int(r["success"]), "steps": r["steps"],
                                                "policy_calls": r["policy_calls"], "wall_s": round(wall, 1)})
        key = (tid, r["success"])
        if key not in saved:
            name = f"task_{tid}_{'success' if r['success'] else 'failure'}_init{init}.mp4"
            tmp = vid_vol / name
            imageio.mimwrite(tmp, r["frames"], fps=A["video"]["fps"], codec="libx264", quality=6, macro_block_size=16)
            if tmp.stat().st_size <= A["video"]["max_push_mb"] * 1e6:
                tmp.replace(vid_git / name); saved[key] = vid_git / name
            else:
                imageio.imwrite(vid_git / name.replace(".mp4", "_still.png"), r["frames"][len(r["frames"]) // 2])
                saved[key] = tmp
        print(f"task {tid} init {init}: success={int(r['success'])} steps={r['steps']} {wall:.0f}s", flush=True)
    env.close()

with open(csv_path) as f:
    rows = list(csv.DictReader(f))
succ = float(np.mean([int(r["success"]) for r in rows]))
gate = "fail" if succ < A["pass_min_success"] else ("flag_possible_setup_mismatch" if succ < A["flag_below_success"] else "pass")
g = {"n_episodes": len(rows), "mean_success": succ, "gate": gate, "pass_min": A["pass_min_success"],
     "flag_below": A["flag_below_success"], "reference": cfg["reference"],
     "per_task": {t: float(np.mean([int(r["success"]) for r in rows if r["task_id"] == str(t)])) for t in range(10)},
     "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
(out / "setup_gate.json").write_text(json.dumps(g, indent=2) + "\n")
ladder.append_run_meta(cfg, "01_setup_eval", {"dtype": A["dtype"], "enable_cuda_graph": A["enable_cuda_graph"],
                                              "mean_success": succ, "gate": gate})
print(f"MEAN SUCCESS {succ:.3f} over {len(rows)} episodes -> gate: {gate} (paper Goal 0.978)")
