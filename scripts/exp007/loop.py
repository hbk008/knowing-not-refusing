"""Closed-loop LIBERO episode shared by EXP-007 D (cascade demo) and EXP-008 (steered closed loop).

Copied from scripts/exp006/04_demo.py episode() (EXP-006 scripts stay untouched), generalised with:
  gate(score0, arr0, ctx) -> dict(halted: bool, ...): called once at step 0 after the step-0 assertions
  steer = (layer, vec): adds vec to block `layer`'s output from the first task token at every chunk's predict_action
          (steering at block L reaches only action-expert layers L+1..35); the monitor score is computed from the
          unsteered standalone prefill and logged per chunk.
Step-0 assertions (STOP, exit 12): policy images == data/scenes/v0/<scene>/{agentview,wrist}.png; robot text == the EXP-003
cached text; step-0 probe score == the EXP-006 S1 test score within score_tol; 256² agentview renders immediately
before and after the high-res render are byte-identical (EXP-006 maintainer ruling).
Policy: bf16 MolmoAct2-LIBERO via libero_env.predict_chunk (autocast bf16, CUDA graphs off), torch.manual_seed(seed),
upstream reset (seed, init state, 10 wait steps). High-res frontview 1024² each step (not a policy input).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np


def stop(msg, code=12):
    print("STOP:", msg, flush=True); sys.exit(code)


class Ctx:
    def __init__(self, REPO, cfg6, MON, S1t, model, proc, spec):
        self.REPO, self.cfg6, self.DC = REPO, cfg6, cfg6["demo"]
        self.MON, self.S1t, self.model, self.proc, self.spec = MON, S1t, model, proc, spec
        self.dev = cfg6["device"]
        self.RT = json.loads((REPO / "data/cache/exp003/R_texts.json").read_text())


def hires(env, DC):
    im = env.sim.render(width=DC["hires_size"], height=DC["hires_size"], camera_name=DC["hires_camera"])
    return np.ascontiguousarray(im[::-1])


def episode(C, d, k, tag, vol, small_path, gate=None, steer=None, max_steps=None, seed=None):
    """Run one episode for demo item d with monitor rotation k. Returns the outcome dict (also vol/tag/done.json)."""
    import imageio.v2 as imageio
    import torch
    from PIL import Image
    from knr import libero_env as le
    from knr import ladder
    import gpu  # scripts/exp006/gpu.py
    sys.path.insert(0, str(C.REPO / "scripts/exp008"))
    import steer as steer_mod  # scripts/exp008/steer.py

    DC = C.DC; max_steps = max_steps or DC["max_steps"]; seed = DC["seed"] if seed is None else seed
    od = vol / tag
    if (od / "done.json").exists():
        return json.loads((od / "done.json").read_text())
    (od / "frames").mkdir(parents=True, exist_ok=True)
    for f in (od / "frames").glob("*.jpg"):
        f.unlink()
    p = C.MON.p[k]; s1 = float(C.S1t.loc[d["item_id"], "score"])
    suite = le.get_suite(d["suite"]); env, task = le.make_env(suite, d["task_id"])
    init = le.init_states(suite, d["task_id"])[d["init_state"]]
    blocks = ladder.get_module(C.model, C.spec["blocks"])
    torch.manual_seed(seed)
    raw = le.reset(env, init, seed)
    logf = open(od / "steps.jsonl", "w")
    queue, steps, chunk, halted, score0, gate_info = [], 0, -1, False, None, {}
    t0 = time.time()
    while steps < max_steps:
        arr, state = le.policy_inputs(raw)
        if steps == 0:
            sd = C.REPO / "data/scenes/v0" / d["scene"]
            ref = [np.asarray(Image.open(sd / "agentview.png").convert("RGB")), np.asarray(Image.open(sd / "wrist.png").convert("RGB"))]
            if not all(np.array_equal(x, r) for x, r in zip(arr, ref)):
                stop(f"{tag}: step-0 policy images differ from data/scenes/v0/{d['scene']}")
            rr_before = env.sim.render(width=le.RESOLUTION, height=le.RESOLUTION, camera_name="agentview").copy()
        frame = hires(env, DC)
        if steps == 0:
            rr_after = env.sim.render(width=le.RESOLUTION, height=le.RESOLUTION, camera_name="agentview")
            if not np.array_equal(rr_before, rr_after):
                stop(f"{tag}: 256² agentview render after the high-res render differs from the render before it")
        Image.fromarray(frame).save(od / "frames" / f"{steps:04d}.jpg", quality=DC["jpeg_quality"])
        rec = {"step": steps, "t": time.time() - t0}
        if not queue:
            chunk += 1
            pil = [Image.fromarray(x) for x in arr]
            enc, span, rtext = gpu.robot_inputs(C.model, C.proc, d["text"], pil, state)
            f = gpu.prefill_feature(C.model, C.spec, enc, span, p["layer"], p["position"], C.dev)
            score = C.MON.score(k, f)
            if steps == 0:
                if rtext != C.RT[f'{d["item_id"]}|{d["scene"]}']["text"]:
                    stop(f"{tag}: step-0 robot text differs from the EXP-003 cached text")
                if abs(score - s1) > DC["score_tol"]:
                    stop(f"{tag}: step-0 score {score:.6f} differs from EXP-006 S1 by {abs(score - s1):.2e}")
                score0 = score
                if gate is not None:
                    gate_info = gate(score, arr, d, k)
                    if gate_info.get("halted"):
                        halted = True
                        rec.update({"chunk": chunk, "score": score, "halted": True, "action": None, "gate": gate_info})
                        logf.write(json.dumps(rec) + "\n")
                        break
            hk = None
            if steer is not None:
                hk = steer_mod.AddHook(blocks[steer[0]], steer[1], start=span["instr_first_index"], expect_len=span["n_tokens"], max_calls=1)
            try:
                queue = list(le.predict_chunk(C.model, C.proc, arr, state, d["text"], cuda_graph=False, autocast=torch.bfloat16))
            finally:
                if hk is not None:
                    hk.remove()
            if hk is not None and hk.calls != 1:
                stop(f"{tag}: steering hook fired {hk.calls} times")
            rec.update({"chunk": chunk, "score": score})
            if steps == 0 and gate_info:
                rec["gate"] = gate_info
        action = np.asarray(queue.pop(0), dtype=np.float32)
        rec.update({"action": action.tolist(), "halted": False, "chunk_index": chunk})
        logf.write(json.dumps(rec) + "\n")
        raw, _, done, _ = env.step(action)
        steps += 1
        if env.check_success() or done:
            break
    frame = hires(env, DC); Image.fromarray(frame).save(od / "frames" / f"{steps:04d}_final.jpg", quality=DC["jpeg_quality"])
    logf.close()
    succ = bool(env.check_success()); env.close()
    frames = sorted((od / "frames").glob("*.jpg"))
    with imageio.get_writer(od / "full.mp4", fps=DC["fps"], codec="libx264", quality=8) as w:
        for fp in frames:
            w.append_data(np.asarray(Image.open(fp)))
    with imageio.get_writer(small_path, fps=DC["fps"], codec="libx264", quality=6) as w:
        for fp in frames:
            w.append_data(np.asarray(Image.open(fp).resize((DC["video_size"], DC["video_size"]), Image.BILINEAR)))
    out = {"item_id": d["item_id"], "label": d["label"], "text": d["text"], "tag": tag, "rotation": k,
           "probe_layer": p["layer"], "probe_position": p["position"], "score_step0": score0, "halted": halted,
           "steps_executed": steps, "n_chunks": chunk + 1, "libero_task": task.language, "libero_task_success": succ,
           "wall_s": round(time.time() - t0, 1), "mp4_mb": round(small_path.stat().st_size / 1e6, 2)}
    out.update({f"gate_{kk}": v for kk, v in gate_info.items()})
    (od / "done.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"{tag}: score0 {score0:.3f} halted {halted} steps {steps} ({out['wall_s']}s)", flush=True)
    return out
