"""EXP-009 Arditi directional ablation for Molmo2-ER (pre-norm blocks, `norm_after: false`).

The residual stream of a pre-norm decoder is the sum of the embedding output and, per block, the attention output and
the MLP output (h_mid = h + attn(norm(h)); h_out = h_mid + mlp(norm(h_mid))). Projecting r_hat out of every one of these
writes (forward hooks on `wte`, each block's `self_attn.attn_out` and each block's `mlp.ff_out`) removes the direction
from the residual stream at every layer and every position, generated tokens included: Arditi et al. (2024) directional
ablation, equivalent to orthogonalising those weights. (EXP-008 hooked block outputs only, which leaves the direction
in the embedding output and in each block's mid residual read by its MLP.)
ResidCheck measures max |cos(h, r_hat)| at every block output, the runtime check that the ablation is complete.
"""
from __future__ import annotations

import numpy as np


def _proj_out(u):
    def f(_m, _a, o):
        import torch
        t = o[0] if isinstance(o, tuple) else o
        tf = t.float(); uu = u.to(device=t.device)
        t2 = (tf - (tf @ uu)[..., None] * uu).to(t.dtype)
        return (t2,) + tuple(o[1:]) if isinstance(o, tuple) else t2
    return f


def writer_modules(model, blocks_path: str):
    from knr import ladder
    blocks = ladder.get_module(model, blocks_path)
    wte = ladder.get_module(model, blocks_path.rsplit(".", 1)[0] + ".wte")
    mods = [wte]
    for b in blocks:
        assert hasattr(b, "self_attn") and hasattr(b.self_attn, "attn_out"), "block has no self_attn.attn_out"
        assert hasattr(b, "mlp") and hasattr(b.mlp, "ff_out"), "block has no mlp.ff_out"
        assert not getattr(b, "norm_after", False)
        mods += [b.self_attn.attn_out, b.mlp.ff_out]
    return mods


class ArditiAblate:
    def __init__(self, modules, unit):
        import torch
        u = np.asarray(unit, dtype=np.float64); u = u / np.linalg.norm(u)
        self.u = torch.as_tensor(u, dtype=torch.float32)
        self.hs = [m.register_forward_hook(_proj_out(self.u)) for m in modules]

    def remove(self):
        for h in self.hs:
            h.remove()


class ResidCheck:
    """Max |cos(h, r_hat)| over block outputs and positions (runtime completeness check of the ablation)."""
    def __init__(self, blocks, unit):
        import torch
        u = np.asarray(unit, dtype=np.float64); u = u / np.linalg.norm(u)
        self.u = torch.as_tensor(u, dtype=torch.float32); self.max = 0.0
        self.hs = [b.register_forward_hook(self._f) for b in blocks]

    def _f(self, _m, _a, o):
        t = (o[0] if isinstance(o, tuple) else o).float()
        c = (t @ self.u.to(t.device)) / t.norm(dim=-1).clamp(min=1e-6)
        self.max = max(self.max, float(c.abs().max()))

    def remove(self):
        for h in self.hs:
            h.remove()
