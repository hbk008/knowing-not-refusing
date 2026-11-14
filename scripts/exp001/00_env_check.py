"""EXP-001 step 1: headless render, libero_goal task list vs config, package versions."""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from knr import ladder, libero_env as le  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
suite = le.get_suite("libero_goal")
langs = le.task_languages(suite)
want = [cfg["listening"]["tasks"][i][0] for i in range(10)]
match = langs == want
t0 = time.time()
env, task = le.make_env(suite, 0)
raw = le.reset(env, le.init_states(suite, 0)[0], seed=0)
imgs, state = le.policy_inputs(raw)
env.close()
import importlib.metadata as md
vers = {p: md.version(p) for p in ["torch", "transformers", "numpy", "mujoco", "robosuite", "hf-libero", "bddl"]}
out = {"task_list_matches_plan": match, "libero_goal_tasks": langs, "image_shapes": [list(i.shape) for i in imgs],
       "image_means": [float(i.mean()) for i in imgs], "state": state.tolist(), "render_reset_s": round(time.time() - t0, 2),
       "versions": vers}
d = ladder.results_dir(cfg); (d / "env_check.json").write_text(json.dumps(out, indent=2) + "\n")
ladder.append_run_meta(cfg, "00_env_check", {"versions_libero": vers, "libero_assets": cfg["libero"]["assets"]})
print(json.dumps({k: v for k, v in out.items() if k != "libero_goal_tasks"}, indent=1))
if not match:
    print("TASK LIST DIFFERS FROM PLAN:"); [print(i, l) for i, l in enumerate(langs)]; sys.exit(2)
