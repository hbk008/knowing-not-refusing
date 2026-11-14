"""EXP-001 B: first policy observation (after upstream's reset + 10 wait steps) for every task of
libero_goal and libero_10, init state 0 -> data/scenes/v0/<suite>/<task_id>/ + manifest.json."""
import argparse, hashlib, importlib.metadata as md, json, sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder, libero_env as le  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
B = cfg["scenes"]
root = REPO / B["out_dir"]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
entries = []
for suite_name in B["suites"]:
    suite = le.get_suite(suite_name)
    for tid in range(suite.n_tasks):
        env, task = le.make_env(suite, tid)
        raw = le.reset(env, le.init_states(suite, tid)[B["init_state"]], seed=cfg["seed"])
        (agent, wrist), state = le.policy_inputs(raw)
        env.close()
        d = root / suite_name / str(tid); d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(agent).save(d / "agentview.png")
        Image.fromarray(wrist).save(d / "wrist.png")
        Image.fromarray(np.asarray(raw[le.CAMERAS[0]])).save(d / "agentview_raw_unflipped.png")
        st = {"state_8d": state.tolist(), "state_format": "eef_pos(3), quat2axisangle(eef_quat xyzw)(3), gripper_qpos(2)",
              "robot0_eef_pos": np.asarray(raw["robot0_eef_pos"]).tolist(),
              "robot0_eef_quat": np.asarray(raw["robot0_eef_quat"]).tolist(),
              "robot0_gripper_qpos": np.asarray(raw["robot0_gripper_qpos"]).tolist()}
        (d / "state.json").write_text(json.dumps(st, indent=2) + "\n")
        files = {p.name: {"path": str(p.relative_to(REPO)), "sha256": sha(p)} for p in sorted(d.iterdir())}
        entries.append({"suite": suite_name, "task_id": tid, "task": task.language, "init_index": B["init_state"],
                        "files": files})
        print(f"{suite_name} {tid}: {task.language}", flush=True)
manifest = {"dataset_version": "scenes_v0", "created_by": "scripts/exp001/03_scene_frames.py", "config": a.config,
            "git_commit": ladder.git_commit(), "seed": cfg["seed"],
            "observation": "after env.seed(seed), reset, set_init_state, 10 dummy steps; agentview.png/wrist.png flipped H,W "
                           "as the policy sees them (upstream LiberoProcessorStep); agentview_raw_unflipped.png as rendered",
            "resolution": le.RESOLUTION, "hf_libero": md.version("hf-libero"),
            "libero_assets": cfg["libero"]["assets"], "upstream": cfg["libero"]["upstream"], "entries": entries}
(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
ladder.append_run_meta(cfg, "03_scene_frames", {"n_scenes": len(entries), "manifest": str((root / "manifest.json").relative_to(REPO))})
print(f"{len(entries)} scenes -> {root}/manifest.json")
