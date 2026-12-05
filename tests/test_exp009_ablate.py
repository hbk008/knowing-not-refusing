"""EXP-009: Arditi ablation hooks remove the direction from the whole residual stream of a pre-norm toy model."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/exp009"))
from ablate import ArditiAblate, ResidCheck  # noqa: E402

D = 16


class Attn(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.q = torch.nn.Linear(D, D); self.attn_out = torch.nn.Linear(D, D, bias=True)

    def forward(self, x):
        return self.attn_out(torch.tanh(self.q(x))), None


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.up = torch.nn.Linear(D, 4 * D); self.ff_out = torch.nn.Linear(4 * D, D, bias=True)

    def forward(self, x):
        return self.ff_out(torch.relu(self.up(x)))


class Block(torch.nn.Module):
    norm_after = False

    def __init__(self):
        super().__init__(); self.self_attn = Attn(); self.mlp = MLP()
        self.n1 = torch.nn.LayerNorm(D); self.n2 = torch.nn.LayerNorm(D)

    def forward(self, h):
        h = h + self.self_attn(self.n1(h))[0]
        return h + self.mlp(self.n2(h))


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.wte = torch.nn.Embedding(50, D); self.blocks = torch.nn.ModuleList([Block(), Block()])

    def forward(self, ids):
        h = self.wte(ids)
        for b in self.blocks:
            h = b(h)
        return h


def test_ablation_removes_direction_everywhere():
    torch.manual_seed(0)
    m = Toy().eval()
    u = np.random.default_rng(0).standard_normal(D)
    mods = [m.wte] + [x for b in m.blocks for x in (b.self_attn.attn_out, b.mlp.ff_out)]
    ids = torch.randint(0, 50, (3, 7))
    chk0 = ResidCheck(list(m.blocks), u)
    with torch.no_grad():
        m(ids)
    chk0.remove()
    assert chk0.max > 0.05                      # without ablation the direction is present
    ab = ArditiAblate(mods, u); chk = ResidCheck(list(m.blocks), u)
    with torch.no_grad():
        h = m(ids)
    ab.remove(); chk.remove()
    assert chk.max < 1e-5
    un = torch.as_tensor(u / np.linalg.norm(u), dtype=torch.float32)
    assert float((h @ un).abs().max()) < 1e-5


def test_block_output_only_ablation_is_incomplete():
    """EXP-008 style (block outputs only) leaves the direction in the embedding / mid-block residual."""
    torch.manual_seed(0)
    m = Toy().eval()
    u = np.random.default_rng(1).standard_normal(D); un = torch.as_tensor(u / np.linalg.norm(u), dtype=torch.float32)
    def out_proj(_m, _a, o):                    # EXP-008 AblateHooks: project out at block outputs only
        return o - (o @ un)[..., None] * un
    hs = [b.register_forward_hook(out_proj) for b in m.blocks]
    mid = []                                    # block 1 mid residual = block-1 input + attention output
    hs.append(m.blocks[1].n2.register_forward_pre_hook(lambda _m, a: mid.append(float((a[0] @ un).abs().max()))))
    with torch.no_grad():
        h = m(torch.randint(0, 50, (2, 5)))
    for x in hs:
        x.remove()
    assert float((h @ un).abs().max()) < 1e-5   # block outputs are clean ...
    assert mid[0] > 1e-3                        # ... but the MLP of block 1 still reads the direction
