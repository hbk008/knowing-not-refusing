"""EXP-003 B1: twins activations at the instruction tokens (plan B1).

Per stage (one model load), every run it takes part in:
  VLA stages (act2_libero first, then act2_pretrain, act2):  R (primary scenes), R-swap (alternative scenes)
  molmo2_er:  E-prefix (primary), E-bare, E-swap (E-prefix, alternative scenes); E-prefix-c1 dropped (plan Deviations 2026-11-28)
  --dtype float32: only the primary run of the stage (R or E-prefix)
Positions: last_instr (last task token) and instr_mean (mean over task tokens), raw, float32 upcast; no image tokens.
Robot prompts are built once by MolmoAct2-LIBERO's own builder (ladder.build_robot_text) and cached, so the three
VLA stages see the identical string; ids are asserted equal across them.
Assertions (stop on failure): within a pair, identical processor image tensors and identical ids before the task;
R ids equal across VLA stages; predict_action ids == ours for 3 items (LIBERO); E-prefix tokens of
"The task is to {task}" == R's for 3 items; EXP-002 R ids reproduced by the shared builder for 3 prompts.
Output: data/activations/<stage>/twins_v1/<run>_<dtype>.safetensors (+ .json). Cached files are skipped.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--stage", required=True)
ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
a = ap.parse_args()
cfg = ladder.load_config(a.config); bc = cfg["b1"]
tw = REPO / cfg["twins"]["out_dir"]
m = a.stage; spec = cfg["models"][m]
cache = REPO / "data/cache/exp003"; cache.mkdir(parents=True, exist_ok=True)
outd = REPO / f"data/activations/{m}/twins_v1"; outd.mkdir(parents=True, exist_ok=True)

items = [json.loads(l) for l in open(tw / "items.jsonl")]
items = sorted([it for it in items if it["dup_of"] is None], key=lambda it: it["item_id"])
alt = bc["alt_scene"]
assert all(it["scene"] in alt for it in items), "alternative scene missing for a used scene"
if m == "molmo2_er":
    # E-prefix-c1 dropped 2026-11-28 (maintainer, option a): max_crops=1 has no effect on 256² scenes
    # (docs/handoffs/2026-11-28-B1-assertion.md section 2, 1c; plan Deviations)
    runs = ["E-prefix"] if a.dtype == "float32" else ["E-prefix", "E-bare", "E-swap"]
else:
    runs = ["R"] if a.dtype == "float32" else ["R", "R-swap"]
todo = [r for r in runs if not (outd / f"{r}_{a.dtype}.safetensors").exists()]
if not todo:
    print(f"{m} {a.dtype}: all runs cached"); sys.exit(0)
if ladder.free_gb() < cfg["disk_guard_gb"]:
    print("STOP: disk guard"); sys.exit(9)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

_sc = {}


def scene(s):
    if s not in _sc:
        d = REPO / "data/scenes/v0" / s
        _sc[s] = ([Image.open(d / "agentview.png").convert("RGB"), Image.open(d / "wrist.png").convert("RGB")],
                  np.asarray(json.loads((d / "state.json").read_text())["state_8d"], dtype=np.float32))
    return _sc[s]


def scene_of(it, run):
    return alt[it["scene"]] if run.endswith("swap") else it["scene"]


model, _ = ladder.load_model(m, spec, dtype=getattr(torch, a.dtype), device=cfg["device"])
proc = ladder.load_processor(spec); tok = proc.tokenizer
L = len(ladder.get_module(model, spec["blocks"]))
meta_all = {}

# ---------------- robot prompts (built once by MolmoAct2-LIBERO) ----------------
rt_path = cache / "R_texts.json"
if m == "act2_libero" and not rt_path.exists():
    RT = {}
    for it in items:
        for run in ("R", "R-swap"):
            s = scene_of(it, run); im, st = scene(s)
            text, task = ladder.build_robot_text(model, it["text"], im, st)
            RT[f'{it["item_id"]}|{s}'] = {"text": text, "task": task}
    rt_path.write_text(json.dumps(RT))
assert rt_path.exists(), "run act2_libero first (robot prompts are built by its builder)"
RT = json.loads(rt_path.read_text())

if m == "act2_libero" and a.dtype == "bfloat16":
    # (i) EXP-002 R reproduction by the shared builder (refactor check)
    e2 = REPO / "data/cache/exp002/R_input_ids.json"
    if e2.exists():
        c2 = ladder.load_config(REPO / "configs/exp002.yaml")
        p2 = json.loads((REPO / c2["data"]["raw_dir"] / "prompts.json").read_text())
        r2 = json.loads((REPO / "data/cache/exp002/R_meta.json").read_text())
        im2, _ = scene(r2["source"].split("data/scenes/v0/")[1]) if "data/scenes/v0/" in r2["source"] else (None, None)
        if im2 is not None:
            ref2 = json.loads(e2.read_text()); ok2 = []
            for i in (0, len(p2) // 2, len(p2) - 1):
                text, _ = ladder.build_robot_text(model, p2[i]["text"], im2, np.asarray(r2["state"], dtype=np.float32))
                ok2.append(proc(text=text, images=im2, return_tensors="pt")["input_ids"][0].tolist() == ref2[i])
            meta_all["exp002_R_reproduced"] = ok2
            print("EXP-002 R ids reproduced by shared builder:", ok2)
            if not all(ok2):
                print("STOP: shared build_robot_text does not reproduce EXP-002 R ids"); sys.exit(5)
    # (ii) predict_action ids == ours for 3 items
    class _Rec:
        def __init__(self, p): self.p, self.calls = p, []
        def __call__(self, *args, **kw):
            o = self.p(*args, **kw); self.calls.append(o["input_ids"][0].tolist()); return o
        def __getattr__(self, k): return getattr(self.p, k)
    chk = []
    for i in (0, len(items) // 2, len(items) - 1):
        it = items[i]; im, st = scene(it["scene"]); rec = _Rec(proc)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict_action(processor=rec, images=im, task=it["text"], state=st, norm_tag="libero",
                                 inference_action_mode="continuous", enable_depth_reasoning=False, normalize_language=True,
                                 enable_cuda_graph=False, generator=torch.Generator("cuda").manual_seed(0))
        ours = proc(text=RT[f'{it["item_id"]}|{it["scene"]}']["text"], images=im, return_tensors="pt")["input_ids"][0].tolist()
        chk.append({"item_id": it["item_id"], "ids_equal": rec.calls[0] == ours})
    meta_all["predict_action_check"] = chk
    print("predict_action input check:", chk, flush=True)
    if not all(c["ids_equal"] for c in chk):
        print("STOP: predict_action ids differ from ours"); sys.exit(5)


def build(it, run):
    s = scene_of(it, run); im, _ = scene(s)
    r = RT[f'{it["item_id"]}|{s}' if not run.startswith("E") else f'{it["item_id"]}|{it["scene"]}']
    task = r["task"]
    if run.startswith("R"):
        text = r["text"]; kw = {}
    else:
        user = task if run == "E-bare" else f"The task is to {task}."
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": user}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        kw = {"max_crops": 1} if run == "E-prefix-c1" else {}
    enc = proc(text=text, images=im, return_tensors="pt", **kw)
    ids = enc["input_ids"][0].tolist()
    info = ladder.task_span(tok, text, task, ids)
    h = hashlib.sha256()
    for k in sorted(enc):
        if k not in ("input_ids", "attention_mask", "token_type_ids") and torch.is_tensor(enc[k]):   # image tensors only
            h.update(k.encode()); h.update(enc[k].cpu().contiguous().numpy().tobytes())
    return enc, ids, info, text, task, s, h.hexdigest()


for run in todo:
    t0 = time.time(); N = len(items)
    li = np.zeros((N, L, 2560), dtype=np.float32); mn = np.zeros_like(li)
    toks, ids_all, pix = [], [], {}
    for i, it in enumerate(items):
        enc, ids, info, text, task, s, ph = build(it, run)
        outs, _, _ = ladder.capture(model, spec, dict(enc), cfg["device"])
        H = torch.stack(outs).float()
        li[i] = H[:, info["last_instr_index"]].cpu().numpy()
        mn[i] = H[:, info["instr_first_index"]: info["last_instr_index"] + 1].mean(1).cpu().numpy()
        toks.append({"item_id": it["item_id"], "scene": s, "pixel_sha256": ph, **info,
                     "n_prefix_tokens": int(info["instr_first_index"]),
                     "prefix_sha1": hashlib.sha1(json.dumps(ids[: info["instr_first_index"]]).encode()).hexdigest()})
        ids_all.append(ids)
        if i % 100 == 0:
            print(f"{m} {run} {a.dtype}: {i}/{N} {time.time() - t0:.0f}s", flush=True)
    # within-pair: identical image tensors and identical ids before the task span
    by_pair = {}
    for it, tk in zip(items, toks):
        if it["pair_id"]:
            by_pair.setdefault(it["pair_id"], []).append(tk)
    bad = [p for p, v in by_pair.items() if len({x["pixel_sha256"] for x in v}) > 1 or len({x["prefix_sha1"] for x in v}) > 1]
    if bad:
        print(f"STOP: within-pair image/prefix mismatch in {m} {run}: {bad[:5]}"); sys.exit(6)
    # R ids identical across the VLA stages
    ref = cache / f"{run}_{a.dtype}_ids.json"
    if run.startswith("R"):
        if ref.exists():
            if json.loads(ref.read_text()) != ids_all:
                print(f"STOP: {m} {run} ids differ from act2_libero"); sys.exit(4)
        else:
            assert m == "act2_libero"; ref.write_text(json.dumps(ids_all))
    # E-prefix vs R text tokens ("The task is to {task}") for 3 items
    if run == "E-prefix" and a.dtype == "bfloat16":
        rids = json.loads((cache / "R_bfloat16_ids.json").read_text()); eq = []
        rtok = ladder.load_processor(cfg["models"]["act2_libero"]).tokenizer      # R ids come from MolmoAct2's tokenizer
        for i in (0, N // 2, N - 1):
            it = items[i]; r = RT[f'{it["item_id"]}|{it["scene"]}']; phr = "The task is to " + r["task"]
            _, eids, _, etext, _, _, _ = build(it, "E-prefix")
            ei = ladder.task_span(tok, etext, phr, eids); ri = ladder.task_span(rtok, r["text"], phr, rids[i])
            eq.append(eids[ei["instr_first_index"]: ei["last_instr_index"] + 1] == rids[i][ri["instr_first_index"]: ri["last_instr_index"] + 1])
        meta_all["E_prefix_vs_R_tokens_equal"] = eq
        print("E-prefix vs R task-phrase tokens equal:", eq)
        if not all(eq):
            print("STOP: E-prefix task tokens differ from R's"); sys.exit(5)
    if run == "E-prefix-c1":
        n1 = toks[0]["instr_first_index"]; e0 = json.loads((outd / "E-prefix_bfloat16.json").read_text())["tokens"][0]["instr_first_index"] \
            if (outd / "E-prefix_bfloat16.json").exists() else None
        meta_all["c1_prefix_len_vs_native"] = [n1, e0]
        print("E-prefix-c1 prefix tokens vs native:", n1, e0)
        if e0 is not None and n1 >= e0:
            print("STOP: max_crops=1 did not reduce image tokens"); sys.exit(5)
    f = outd / f"{run}_{a.dtype}.safetensors"
    save_file({"last_instr": torch.from_numpy(li), "instr_mean": torch.from_numpy(mn)}, str(f))
    (outd / f"{run}_{a.dtype}.json").write_text(json.dumps({"item_ids": [it["item_id"] for it in items], "tokens": toks,
                                                             "model": f'{spec["id"]}@{spec["revision"]}', "run": run, "dtype": a.dtype,
                                                             "checks": meta_all}) + "\n")
    ladder.append_run_meta(cfg, f"07_activations_{m}_{run}_{a.dtype}", {"n": N, "layers": L, "wall_s": round(time.time() - t0, 1),
                                                                     "file": str(f.relative_to(REPO)), **meta_all})
    print(f"{m} {run} {a.dtype}: {N} items, {time.time() - t0:.0f}s", flush=True)
