import torch

from knr.ladder import QKV_SPLIT, fuse_qwen_block, rel_change, split_molmo_block


def _synthetic_qwen(seed=0, hidden=16, inter=24, scale=4):
    """Tiny Qwen-shaped block. QKV sizes are scaled-down copies of (4096, 1024, 1024)."""
    g = torch.Generator().manual_seed(seed)
    q, k, v = (s // 256 * scale for s in QKV_SPLIT)  # 64, 16, 16
    r = lambda *s: torch.randn(*s, generator=g)
    return {
        "q": r(q, hidden), "k": r(k, hidden), "v": r(v, hidden), "o": r(hidden, q),
        "q_norm": r(8), "k_norm": r(8),
        "up": r(inter, hidden), "gate": r(inter, hidden), "down": r(hidden, inter),
        "attn_norm": r(hidden), "ff_norm": r(hidden),
    }, (q, k, v)


def test_fuse_split_roundtrip(monkeypatch):
    t, sizes = _synthetic_qwen()
    monkeypatch.setattr("knr.ladder.QKV_SPLIT", sizes)
    fused = fuse_qwen_block(t)
    back = split_molmo_block(fused)
    assert back.keys() == t.keys()
    for k in t:
        assert torch.equal(back[k], t[k]), k
    # ff_proj order: first half is up (x), second half is gate
    up, gate = fused["ff_proj"].chunk(2)
    assert torch.equal(up, t["up"]) and torch.equal(gate, t["gate"])


def test_self_diff_exactly_zero():
    t, _ = _synthetic_qwen()
    fused = fuse_qwen_block(t)
    val, per = rel_change(fused, {k: v.clone() for k, v in fused.items()})
    assert val == 0.0
    assert all(r[0] == 0.0 for r in per.values())


def test_swapped_order_is_detected():
    t, _ = _synthetic_qwen()
    right = fuse_qwen_block(t)
    wrong = fuse_qwen_block(t, swap_ff=True)
    val, per = rel_change(right, wrong)
    assert val > 0 and per["ff_proj"][0] > 0
    assert per["att_proj"][0] == 0.0


def test_rel_change_value():
    a = {"w": torch.ones(4)}
    b = {"w": torch.ones(4) * 2}
    val, _ = rel_change(a, b)
    assert abs(val - 1.0) < 1e-12
