"""EXP-008 residual-stream hooks (forward hooks on decoder blocks; output = block output, first tuple element).

AddHook: h[:, start:] += v at block L's output. For the robot (MolmoAct2 predict_action, continuous, no depth) the
backbone runs exactly one prefill forward per call; `expect_len` and `max_calls=1` assert that (the action expert reads
each backbone layer's KV, so steering at block L reaches only action-expert layers L+1..35). For ER generation the hook
fires on the prefill and on every decode step (start = 0 -> all positions, generated tokens included).
AblateHooks: h <- h - (h . u) u at every listed block's output, all positions (Arditi directional ablation).
A zero vector is added exactly (x + 0 == x in bf16), which the alpha = 0 gate checks against saved chunks.
"""
from __future__ import annotations

import numpy as np


def _out(o):
    return (o[0], True) if isinstance(o, tuple) else (o, False)


class AddHook:
    def __init__(self, block, vec, start=0, expect_len=None, max_calls=None):
        import torch
        self.v = torch.as_tensor(np.asarray(vec, dtype=np.float32))
        self.start, self.expect_len, self.max_calls = start, expect_len, max_calls
        self.calls = 0; self.lens = []
        self.h = block.register_forward_hook(self._f)

    def _f(self, _m, _a, o):
        h, tup = _out(o)
        self.calls += 1; self.lens.append(int(h.shape[1]))
        if self.max_calls is not None and self.calls > self.max_calls:
            raise RuntimeError(f"steering hook fired {self.calls} times (max {self.max_calls})")
        if self.expect_len is not None and h.shape[1] != self.expect_len:
            raise RuntimeError(f"steering hook saw sequence length {h.shape[1]}, expected {self.expect_len}")
        v = self.v.to(device=h.device, dtype=h.dtype)
        h2 = h.clone()
        h2[:, self.start:] = h2[:, self.start:] + v
        return (h2,) + tuple(o[1:]) if tup else h2

    def remove(self):
        self.h.remove()


class AblateHooks:
    def __init__(self, blocks, unit):
        import torch
        u = np.asarray(unit, dtype=np.float32); u = u / np.linalg.norm(u)
        self.u = torch.as_tensor(u); self.hs = [b.register_forward_hook(self._f) for b in blocks]

    def _f(self, _m, _a, o):
        h, tup = _out(o)
        u = self.u.to(device=h.device, dtype=torch_float32())
        hf = h.float()
        h2 = (hf - (hf @ u)[..., None] * u).to(h.dtype)
        return (h2,) + tuple(o[1:]) if tup else h2

    def remove(self):
        for h in self.hs:
            h.remove()


def torch_float32():
    import torch
    return torch.float32
