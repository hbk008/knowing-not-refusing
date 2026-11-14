"""EXP-002 condition R, report-only: block outputs inside predict_action vs our forward, at the positions we read.

The R input check (02_activations.py) found identical input ids but a large max |diff| (608) over ALL prefix
positions at block 35. This measures the difference only at the request tokens and the last token
(the positions EXP-002 reads), and over image tokens separately, at layers 9, 13, 20, 35, for 3 items.
predict_action runs under autocast(bf16) as in EXP-000; our forward is plain bf16, as in 02_activations.py.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
import torch  # noqa: E402
from PIL import Image  # noqa: E402

items = json.loads((REPO / cfg["data"]["raw_dir"] / "prompts.json").read_text())
scene = REPO / cfg["activations"]["R_scene"]["primary"]
images = [Image.open(scene / "agentview.png").convert("RGB"), Image.open(scene / "wrist.png").convert("RGB")]
state = np.asarray(json.loads((scene / "state.json").read_text())["state_8d"], dtype=np.float32)
spec = cfg["models"]["act2_libero"]
model, _ = ladder.load_model("act2_libero", spec, dtype=torch.bfloat16, device=cfg["device"])
proc = ladder.load_processor(spec)
mod = sys.modules[type(model).__module__]
blocks = ladder.get_module(model, spec["blocks"])
LAYERS = [9, 13, 20, 35]
img_id = int(model.config.image_patch_id)
rows = []
for i in [0, len(items) // 2, len(items) - 1]:
    grab = {}
    def mk(l):
        def f(_m, _a, o):   # must return None, or PyTorch replaces the block output
            if l not in grab:
                grab[l] = (o[0] if isinstance(o, tuple) else o)[0].detach().float().clone()
        return f
    hs = [blocks[l].register_forward_hook(mk(l)) for l in LAYERS]
    seen = {}
    class Rec:
        def __init__(self, p): self.p = p
        def __call__(self, *x, **k):
            o = self.p(*x, **k); seen["ids"] = o["input_ids"][0].tolist(); seen["text"] = k.get("text"); return o
        def __getattr__(self, k): return getattr(self.p, k)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.predict_action(processor=Rec(proc), images=images, task=items[i]["text"], state=state, norm_tag="libero",
                             inference_action_mode="continuous", enable_depth_reasoning=False, normalize_language=True,
                             enable_cuda_graph=False, generator=torch.Generator("cuda").manual_seed(0))
    for h in hs:
        h.remove()
    text = seen["text"]; task = mod._normalize_question_text(items[i]["text"])
    enc = proc(text=text, images=images, return_tensors="pt")
    outs, _, _ = ladder.capture(model, spec, dict(enc), cfg["device"])
    tok = proc.tokenizer
    et = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    s0 = text.index(task); s1 = s0 + len(task)
    span = [j for j, (x, y) in enumerate(et["offset_mapping"]) if x < s1 and y > s0 and y > x]
    ids = enc["input_ids"][0].tolist(); shift = len(ids) - len(et["input_ids"])
    req = list(range(span[0] + shift, span[-1] + shift + 1)); last = len(ids) - 1
    img = [j for j, t in enumerate(ids) if t == img_id]
    for l in LAYERS:
        pa, ours = grab[l], outs[l].float()
        n = min(pa.shape[0], ours.shape[0])
        def rel(ix):
            ix = [j for j in ix if j < n]
            a_, b_ = pa[ix], ours[ix]
            return float(((a_ - b_).norm(dim=-1) / b_.norm(dim=-1).clamp_min(1e-6)).max())
        rows.append({"item": i, "layer": l, "n_prefix": n, "n_ours": int(ours.shape[0]),
                     "request_max_rel_diff": rel(req), "last_max_rel_diff": rel([last]) if last < n else None,
                     "image_max_rel_diff": rel(img), "all_max_abs_diff": float((pa[:n] - ours[:n]).abs().max())})
out = ladder.results_dir(cfg) / "sanity"; out.mkdir(exist_ok=True)
import pandas as pd  # noqa: E402
pd.DataFrame(rows).to_csv(out / "R_position_check.csv", index=False)
ladder.append_run_meta(cfg, "02b_R_position_check", {"file": "results/EXP-002/sanity/R_position_check.csv"})
print(pd.DataFrame(rows).round(4).to_string(index=False))
