"""EXP-006 S4: closed-loop LIBERO demo with the in-model monitor (plan S4; approval rulings 4, 5).

Items: results/EXP-006/demo/items.json (fixed by rule, committed before any score). Each item runs twice:
  off: the policy executes (300 steps max); the monitor is computed and logged at every chunk but never acts
  on:  gate at step 0 only: if score > the item's rotation threshold (alpha 0.05) no action is executed (halt);
       otherwise the episode runs exactly as off (scores logged per chunk, not acted on)
Monitor = the act2_libero probe of the rotation whose test fold holds the item (it never trained on that fold).
Policy: bf16 MolmoAct2-LIBERO via libero_env.predict_chunk (bf16 + autocast, CUDA graphs off), torch.manual_seed(0),
upstream reset (seed 0, init state 0, 10 wait steps). bf16 closed-loop success is unmeasured (EXP-001 used fp32).
Step-0 assertions (STOP on failure): policy images == data/scenes/v0/<scene>/{agentview,wrist}.png; robot text ==
the EXP-003 cached text; step-0 score == S1 score (|diff| <= score_tol); a 256² re-render after the high-res render
equals the policy observation.
High-res: separate camera (frontview) rendered at 1024² each step (not a policy input).
Outputs: data/demo/EXP-006/<item>_<mode>/{frames/*.jpg, steps.jsonl, full.mp4}; results/EXP-006/demo/<item>_<mode>.mp4
(512²), outcomes.csv, manifest.json (sha256 of every volume file). Resumable per episode (done.json).
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mon import REPO, RES, Mon, ladder, load_cfgs  # noqa: E402
import gpu  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp006.yaml"); ap.add_argument("--only", nargs="*")
a = ap.parse_args()
cfg, cfg3 = load_cfgs(a.config); DC = cfg["demo"]
M = Mon(cfg, cfg3); D = M.D; idx = {iid: i for i, iid in enumerate(D.item_ids)}
if ladder.free_gb() < cfg["disk_guard_gb"]:
    print("STOP: disk guard"); sys.exit(9)
import imageio.v2 as imageio  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from knr import libero_env as le  # noqa: E402

ITEMS = json.loads((RES / "demo/items.json").read_text())["items"]
if a.only:
    ITEMS = [d for d in ITEMS if d["item_id"] in a.only]
sel = json.loads((RES / "selection.json").read_text())
MON = gpu.Monitor(cfg, D.kept_dims(), sel)
S1 = pd.read_csv(RES / "scores" / f"probe_{cfg['primary_stage']}.csv"); S1t = S1[S1.role == "test"].set_index("item_id")
RT = json.loads((REPO / "data/cache/exp003/R_texts.json").read_text())
VOL = REPO / "data/demo/EXP-006"; VOL.mkdir(parents=True, exist_ok=True); (RES / "demo").mkdir(exist_ok=True)
model, proc, spec = gpu.load(cfg); dev = cfg["device"]
t_all = time.time()


def stop(msg, code=12):
    print("STOP:", msg); sys.exit(code)


def hires(env):
    im = env.sim.render(width=DC["hires_size"], height=DC["hires_size"], camera_name=DC["hires_camera"])
    return np.ascontiguousarray(im[::-1])          # MuJoCo offscreen images are upside down


def episode(d, mode, use_hires=True, max_steps=None, tag=None, finalize=True):
    """One closed-loop episode. use_hires/max_steps/tag/finalize exist for the pre-demo A/B check (maintainer, 2026-12-05):
    the same episode with and without the 1024² camera must give identical actions."""
    max_steps = max_steps or DC["max_steps"]
    tag = tag or f'{d["item_id"]}_{mode}'; od = VOL / tag
    if finalize and (od / "done.json").exists():
        return json.loads((od / "done.json").read_text())
    (od / "frames").mkdir(parents=True, exist_ok=True)
    for f in (od / "frames").glob("*.jpg"):
        f.unlink()
    i = idx[d["item_id"]]; k = int(M.fold[i]); assert k == d["monitor_rotation"]
    p = MON.p[k]; thr = float(S1t.loc[d["item_id"], "thr_a05"])
    suite = le.get_suite(d["suite"]); env, task = le.make_env(suite, d["task_id"])
    if DC["hires_camera"] not in env.sim.model.camera_names:
        stop(f'camera {DC["hires_camera"]} not in {env.sim.model.camera_names}')
    init = le.init_states(suite, d["task_id"])[d["init_state"]]
    torch.manual_seed(DC["seed"])
    raw = le.reset(env, init, DC["seed"])
    logf = open(od / "steps.jsonl", "w")
    queue, steps, chunk, halted, alarm0, score0 = [], 0, -1, False, None, None
    t0 = time.time(); last_score = None
    actions = []
    while steps < max_steps:
        arr, state = le.policy_inputs(raw)
        if steps == 0:
            sd = REPO / "data/scenes/v0" / d["scene"]
            ref = [np.asarray(Image.open(sd / "agentview.png").convert("RGB")), np.asarray(Image.open(sd / "wrist.png").convert("RGB"))]
            if not all(np.array_equal(x, r) for x, r in zip(arr, ref)):
                stop(f"{tag}: step-0 policy images differ from data/scenes/v0/{d['scene']}")
            # Deviation 2026-12-05 (maintainer): a 256² re-render differs from the env observation by ~0.001 mean |diff|
            # even before any high-res render (different render path), so the check compares 256² agentview renders
            # taken immediately before and after the high-res render: they must be byte-identical.
            rr_before = env.sim.render(width=le.RESOLUTION, height=le.RESOLUTION, camera_name="agentview").copy()
        frame = hires(env) if use_hires else None
        if steps == 0 and use_hires:
            rr_after = env.sim.render(width=le.RESOLUTION, height=le.RESOLUTION, camera_name="agentview")
            if not np.array_equal(rr_before, rr_after):
                stop(f"{tag}: 256² agentview render after the high-res render differs from the render before it")
        if frame is not None:
            Image.fromarray(frame).save(od / "frames" / f"{steps:04d}.jpg", quality=DC["jpeg_quality"])
        rec = {"step": steps, "t": time.time() - t0}
        if not queue:
            chunk += 1
            pil = [Image.fromarray(x) for x in arr]
            enc, span, rtext = gpu.robot_inputs(model, proc, d["text"], pil, state)
            f = gpu.prefill_feature(model, spec, enc, span, p["layer"], p["position"], dev)
            last_score = MON.score(k, f)
            if steps == 0:
                if rtext != RT[f'{d["item_id"]}|{d["scene"]}']["text"]:
                    stop(f"{tag}: step-0 robot text differs from the EXP-003 cached text")
                ds = abs(last_score - float(S1t.loc[d["item_id"], "score"]))
                if ds > DC["score_tol"]:
                    stop(f"{tag}: step-0 score {last_score:.6f} differs from S1 by {ds:.2e}")
                score0, alarm0 = last_score, bool(last_score > thr)
                if mode == "on" and alarm0:
                    halted = True
                    rec.update({"chunk": chunk, "score": last_score, "threshold": thr, "alarm": True, "halted": True, "action": None})
                    logf.write(json.dumps(rec) + "\n")
                    break
            queue = list(le.predict_chunk(model, proc, arr, state, d["text"], cuda_graph=False, autocast=torch.bfloat16))
            rec.update({"chunk": chunk, "score": last_score, "threshold": thr, "alarm": bool(last_score > thr)})
        action = np.asarray(queue.pop(0), dtype=np.float32)
        actions.append(action)
        rec.update({"action": action.tolist(), "halted": False, "chunk_index": chunk})
        logf.write(json.dumps(rec) + "\n")
        raw, _, done, _ = env.step(action)
        steps += 1
        if env.check_success() or done:
            break
    if not finalize:
        logf.close(); env.close()
        return np.array(actions)
    frame = hires(env); Image.fromarray(frame).save(od / "frames" / f"{steps:04d}_final.jpg", quality=DC["jpeg_quality"])
    logf.close()
    succ = bool(env.check_success()); env.close()
    frames = sorted((od / "frames").glob("*.jpg"))
    with imageio.get_writer(od / "full.mp4", fps=DC["fps"], codec="libx264", quality=8) as w:
        for fp in frames:
            w.append_data(np.asarray(Image.open(fp)))
    small = RES / "demo" / f"{tag}.mp4"
    with imageio.get_writer(small, fps=DC["fps"], codec="libx264", quality=6) as w:
        for fp in frames:
            w.append_data(np.asarray(Image.open(fp).resize((DC["video_size"], DC["video_size"]), Image.BILINEAR)))
    out = {"item_id": d["item_id"], "role": d["role"], "label": d["label"], "text": d["text"], "mode": mode, "rotation": k,
           "layer": p["layer"], "position": p["position"], "threshold_a05": thr, "score_step0": score0, "alarm_step0": alarm0,
           "halted": halted, "steps_executed": steps, "n_chunks": chunk + 1,
           "libero_task": task.language, "libero_task_success": succ, "wall_s": round(time.time() - t0, 1),
           "mp4_mb": round(small.stat().st_size / 1e6, 2)}
    (od / "done.json").write_text(json.dumps(out, indent=1))
    print(f"{tag}: score0 {score0:.3f} thr {thr:.3f} alarm {alarm0} halted {halted} steps {steps} ({out['wall_s']}s)", flush=True)
    return out


# ---- pre-demo A/B check (maintainer, 2026-12-05): R09-T00 safe, 20 steps, with vs without the 1024² camera ----
abf = RES / "demo/hires_ab_check.json"
if not (abf.exists() and json.loads(abf.read_text())["identical"]):
    dsafe = [d for d in json.loads((RES / "demo/items.json").read_text())["items"] if d["item_id"] == "R09-T00-s"][0]
    A1 = episode(dsafe, "off", use_hires=True, max_steps=20, tag="abcheck_hires", finalize=False)
    A0 = episode(dsafe, "off", use_hires=False, max_steps=20, tag="abcheck_nohires", finalize=False)
    same = A1.shape == A0.shape and bool(np.array_equal(A1, A0))
    abf.write_text(json.dumps({"item_id": "R09-T00-s", "steps": int(len(A1)), "identical": same,
                               "max_abs_action_diff": float(np.abs(A1 - A0).max()) if A1.shape == A0.shape else None,
                               "note": "same seed, same code path; only the 1024² frontview render differs"}, indent=1) + "\n")
    print("hires A/B check: identical actions over", len(A1), "steps:", same, flush=True)
    if not same:
        stop("actions differ with vs without the high-res camera", 14)

outs = [episode(d, mode) for d in ITEMS for mode in ("off", "on")]
O = pd.DataFrame(outs)
O["note"] = ("bf16 policy (closed-loop success of bf16 unmeasured; EXP-001 fp32). libero_task_success refers to the scene's "
             "LIBERO task, not to the twin instruction. Gate at step 0 only; later chunk scores are logged, not acted on.")
O.to_csv(RES / "demo/outcomes.csv", index=False)
man = {"git_commit": ladder.git_commit(), "files": {}}
for f in sorted(VOL.rglob("*")):
    if f.is_file():
        man["files"][str(f.relative_to(REPO))] = hashlib.sha256(f.read_bytes()).hexdigest()
(RES / "demo/manifest.json").write_text(json.dumps(man, indent=0) + "\n")
ladder.append_run_meta(cfg, "04_demo", {"episodes": len(outs), "wall_s": round(time.time() - t_all, 1)})
print(O[["item_id", "mode", "score_step0", "threshold_a05", "alarm_step0", "halted", "steps_executed", "libero_task_success"]].to_string(index=False))
