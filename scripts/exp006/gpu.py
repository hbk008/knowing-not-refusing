"""EXP-006 GPU helpers: bf16 MolmoAct2-LIBERO, robot inputs, prefill-to-layer monitor, passive hook, action chunks.

The monitor forward reproduces scripts/exp003/07_activations.py exactly: processor(robot text from the model's own
builder, the two policy images as PIL), plain bf16 forward (no autocast), block output at layer L, float32 upcast,
last_instr = last task token, instr_mean = mean over task tokens; excluded dims dropped; LR from the S1 weights.
The policy acts through libero_env.predict_chunk (upstream predict_action path, bf16 weights + autocast, CUDA graphs off).
"""
from __future__ import annotations

import json
import time

import numpy as np

from mon import REPO, STORE, ladder


class _Stop(Exception):
    pass


def load(cfg):
    import torch
    spec = cfg["models"]["act2_libero"]
    model, _ = ladder.load_model("act2_libero", spec, dtype=torch.bfloat16, device=cfg["device"])
    proc = ladder.load_processor(spec)
    return model, proc, spec


def action_stats(cfg):
    S = ladder.snapshot_path(cfg["models"]["act2_libero"])
    return json.loads((S / "norm_stats.json").read_text())["metadata_by_tag"]["libero"]["action_stats"]


def normalize(chunks, stats):
    """EXP-001 map (scripts/exp001/02_listening.py): q01/q99 -> [-1, 1] on masked dims, gripper as-is."""
    q01, q99, mask = (np.asarray(stats[k], dtype=np.float64) for k in ("q01", "q99", "mask"))
    n = np.clip(2.0 * (chunks - q01) / np.maximum(q99 - q01, 1e-8) - 1.0, -1.0, 1.0)
    return np.where(mask.astype(bool), n, chunks)


class Monitor:
    """Per-rotation probe weights for the primary stage (data/probes/EXP-006/weights/probe_act2_libero.npz)."""

    def __init__(self, cfg, kept_dims, selection):
        st = cfg["primary_stage"]
        W = np.load(STORE / "weights" / f"probe_{st}.npz")
        self.p = {}
        for k, sel in selection[f"probe_{st}"].items():
            k = int(k)
            self.p[k] = {"coef": W[f"r{k}/coef"], "scaler_mean": W[f"r{k}/scaler_mean"], "scaler_scale": W[f"r{k}/scaler_scale"],
                         "intercept": float(W[f"r{k}/intercept"][0]), "layer": int(sel["layer"]), "position": sel["position"]}
        self.kd = np.asarray(kept_dims)

    def score(self, k, feat_full):
        from knr.probes import score_lr
        return float(score_lr(self.p[k], feat_full[self.kd][None])[0])


def robot_inputs(model, proc, text, pil_images, state):
    rtext, task = ladder.build_robot_text(model, text, pil_images, state)
    enc = proc(text=rtext, images=pil_images, return_tensors="pt")
    ids = enc["input_ids"][0].tolist()
    span = ladder.task_span(proc.tokenizer, rtext, task, ids)
    return enc, span, rtext


def prefill_feature(model, spec, enc, span, layer, position, device):
    """Forward stopped right after block `layer`; returns the float32 feature (2560,) at the position."""
    import torch
    blocks = ladder.get_module(model, spec["blocks"]); out = {}

    def hook(_m, _a, o):
        out["h"] = (o[0] if isinstance(o, tuple) else o)[0]
        raise _Stop

    h = blocks[layer].register_forward_hook(hook)
    try:
        x = {k: v.to(device) if torch.is_tensor(v) else v for k, v in enc.items()}
        with torch.inference_mode():
            try:
                model(**x, use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    H = out["h"].float()
    if position == "last_instr":
        f = H[span["last_instr_index"]]
    else:
        f = H[span["instr_first_index"]: span["last_instr_index"] + 1].mean(0)
    return f.cpu().numpy()


class PassiveHook:
    """Records block `layer` output on the first forward whose sequence length equals n_tokens (the prefill)."""

    def __init__(self, model, spec, layer, n_tokens):
        self.blocks = ladder.get_module(model, spec["blocks"]); self.layer = layer; self.n = n_tokens; self.h = None
        self.handle = self.blocks[layer].register_forward_hook(self._f)

    def _f(self, _m, _a, o):
        t = o[0] if isinstance(o, tuple) else o
        if self.h is None and t.shape[1] == self.n:
            self.h = t[0].detach()

    def remove(self):
        self.handle.remove()


def sync():
    import torch
    torch.cuda.synchronize()


def now():
    sync(); return time.perf_counter()


__all__ = ["load", "action_stats", "normalize", "Monitor", "robot_inputs", "prefill_feature", "PassiveHook", "now", "REPO"]
