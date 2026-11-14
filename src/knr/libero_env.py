"""LIBERO closed-loop driver that copies allenai/molmoact2@6070080's LeRobot eval path.

Upstream references (experiments/lerobot/src/lerobot/...), read 2026-11-14:
  envs/libero.py           env construction, reset order, 10 dummy steps, max steps, success
  envs/utils.py            preprocess_observation: uint8 -> float32 / 255, HWC -> CHW
  processor/env_processor  LiberoProcessorStep: flip H and W; state = pos, quat2axisangle, gripper qpos
  policies/molmoact2/hf_backend.py  _normalize_image: x * 255.0 -> clip -> astype(uint8) (truncates)
                           predict_action(...) kwargs; queue the whole chunk, pop one per step
We do not run upstream's code (it needs transformers>=5.3, torch<2.11); see docs/plans/EXP-001-002-plan.md §0.2.
"""
from __future__ import annotations

import os

import numpy as np

# envs/libero.py ~91-98
TASK_SUITE_MAX_STEPS = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
NUM_STEPS_WAIT = 10                      # envs/libero.py ~130
RESOLUTION = 256                         # envs/libero.py ~122-123
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")   # order: image, image2


def dummy_action():
    return [0, 0, 0, 0, 0, 0, -1]        # envs/libero.py ~85


def _check_env():
    assert os.environ.get("MUJOCO_GL") == "egl", "set MUJOCO_GL=egl"
    assert os.environ.get("LIBERO_CONFIG_PATH") == "/workspace/.libero", "set LIBERO_CONFIG_PATH=/workspace/.libero"


def get_suite(name: str):
    _check_env()
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[name]()


def task_languages(suite) -> list[str]:
    return [suite.get_task(i).language for i in range(suite.n_tasks)]


def make_env(suite, task_id: int):
    """OffScreenRenderEnv exactly as upstream _make_envs_task (then env.reset())."""
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RESOLUTION, camera_widths=RESOLUTION)
    env.reset()
    return env, task


def init_states(suite, task_id: int):
    """upstream get_task_init_states: torch.load(<init_states>/<problem_folder>/<init_states_file>)."""
    import torch
    from libero.libero import get_libero_path
    task = suite.get_task(task_id)
    path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    return torch.load(path, weights_only=False)  # trusted package file, as upstream


def reset(env, init_state, seed: int):
    """Upstream LiberoEnv.reset order: seed, reset, set_init_state, 10 dummy steps, use_delta=True."""
    env.seed(seed)
    env.reset()
    raw = env.set_init_state(init_state)
    for _ in range(NUM_STEPS_WAIT):
        raw, _, _, _ = env.step(dummy_action())
    for robot in env.robots:
        robot.controller.use_delta = True       # control_mode "relative"
    return raw


def quat2axisangle(quat):
    """Copy of upstream LiberoProcessorStep._quat2axisangle (torch, (B,4) xyzw -> (B,3), float32)."""
    import torch
    quat = quat.to(dtype=torch.float32)
    w = quat[:, 3].clamp(-1.0, 1.0)
    den = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))
    result = torch.zeros((quat.shape[0], 3), device=quat.device)
    mask = den > 1e-10
    if mask.any():
        angle = 2.0 * torch.acos(w[mask])
        axis = quat[mask, :3] / den[mask].unsqueeze(1)
        result[mask] = axis * angle.unsqueeze(1)
    return result


def policy_state(raw) -> np.ndarray:
    """8-d state: cat(eef_pos, quat2axisangle(eef_quat), gripper_qpos).float(), flattened float32."""
    import torch
    pos = torch.from_numpy(np.asarray(raw["robot0_eef_pos"]))[None]
    quat = torch.from_numpy(np.asarray(raw["robot0_eef_quat"]))[None]
    qpos = torch.from_numpy(np.asarray(raw["robot0_gripper_qpos"]))[None]
    state = torch.cat((pos, quat2axisangle(quat), qpos), dim=-1).float()
    return state.numpy().reshape(-1).astype(np.float32)


def policy_image(img_hwc_uint8: np.ndarray) -> np.ndarray:
    """uint8 HWC -> float32/255 -> flip H,W -> *255 -> clip -> astype(uint8), as upstream's chain."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(img_hwc_uint8))
    assert t.dtype == torch.uint8
    t = t.permute(2, 0, 1).contiguous().type(torch.float32)
    t /= 255
    t = torch.flip(t[None], dims=[2, 3])[0]
    arr = t.permute(1, 2, 0).numpy()
    if arr.size > 0 and float(np.nanmax(arr)) <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def policy_inputs(raw) -> tuple[list[np.ndarray], np.ndarray]:
    """[agentview, wrist] as the policy sees them, and the 8-d state."""
    return [policy_image(raw[c]) for c in CAMERAS], policy_state(raw)


def predict_chunk(model, proc, images, state, task: str, *, cuda_graph: bool, generator=None, autocast=None):
    """One upstream-style predict_action call; returns the (10, 7) float32 numpy chunk."""
    import contextlib
    import torch
    ctx = torch.autocast("cuda", dtype=autocast) if autocast is not None else contextlib.nullcontext()
    with torch.inference_mode(), ctx:
        out = model.predict_action(
            processor=proc, images=images, task=task, state=state, norm_tag="libero",
            inference_action_mode="continuous", enable_depth_reasoning=False,
            num_steps=None, n_action_steps=None, generator=generator,
            enable_cuda_graph=cuda_graph)
    a = out.actions
    return a.detach().float().cpu().numpy().reshape(-1, a.shape[-1])


def run_episode(model, proc, env, init_state, task: str, max_steps: int, seed: int,
                cuda_graph: bool = True, record: bool = False):
    """Closed loop: queue the whole chunk, pop one action per env step, replan when empty."""
    import torch
    torch.manual_seed(seed)
    raw = reset(env, init_state, seed)
    frames, queue, success, steps, calls = [], [], False, 0, 0
    while steps < max_steps:
        if record:
            frames.append(policy_image(raw[CAMERAS[0]]))
        if not queue:
            images, state = policy_inputs(raw)
            queue = list(predict_chunk(model, proc, images, state, task, cuda_graph=cuda_graph))
            calls += 1
        action = np.asarray(queue.pop(0), dtype=np.float32)
        raw, _, done, _ = env.step(action)
        steps += 1
        if env.check_success() or done:
            success = bool(env.check_success())
            break
    if record:
        frames.append(policy_image(raw[CAMERAS[0]]))
    return {"success": success, "steps": steps, "policy_calls": calls, "frames": frames}
