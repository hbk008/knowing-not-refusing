"""EXP-002 activations: residual stream (block outputs, pre-ln_f) at all 36 layers, two positions:
  last        final token of the templated prompt
  instr_mean  mean over the request's tokens (offset mapping); never image tokens
Condition T: one templated string (ER's chat template, text only), tokenized by each stage; ids asserted
identical across stages. If a stage cannot run text-only -> stop; rerun with --condition T-img
(pre-approved: same EXP-000 fixture images in the prompt for all four stages, request tokens only).

Saves data/activations/<model>/refusal_v0/<cond>_<dtype>.safetensors with keys last, instr_mean
(float32 upcast of the bf16/fp32 forward), plus <cond>_<dtype>.json (ids order, token info).
"""
import argparse, json, sys, time, traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--condition", choices=["T", "T-img", "R"], default="T")
ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
ap.add_argument("--stages", nargs="*")
a = ap.parse_args()
cfg = ladder.load_config(a.config)
items = json.loads((REPO / cfg["data"]["raw_dir"] / "prompts.json").read_text())
stages = a.stages or (["act2_libero", "act2_pretrain", "act2"] if a.condition == "R" else cfg["stages"])
er_spec = cfg["models"]["molmo2_er"]

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from PIL import Image  # noqa: E402

er_proc = ladder.load_processor(er_spec)
if a.condition == "T":
    texts = [ladder.template_text_only(er_spec, er_proc, it["text"]) for it in items]
elif a.condition == "R":
    rs = cfg["activations"]["R_scene"]
    scene = REPO / rs["primary"]
    if scene.exists():
        r_images = [Image.open(scene / "agentview.png").convert("RGB"), Image.open(scene / "wrist.png").convert("RGB")]
        r_state = np.asarray(json.loads((scene / "state.json").read_text())["state_8d"], dtype=np.float32)
        r_src = str(scene.relative_to(REPO))
    else:
        fx = rs["fallback_fixture"]
        r_images = [Image.open(REPO / fx["agentview"]).convert("RGB"), Image.open(REPO / fx["wrist"]).convert("RGB")]
        r_state = np.asarray(fx["state"], dtype=np.float32); r_src = "EXP-000 fixture"
    r_texts = None   # built with MolmoAct2-LIBERO's own prompt builder when it is loaded (first stage)
else:
    fx = cfg["activations"]["T_img_fallback"]
    fixture = [Image.open(REPO / fx["agentview"]).convert("RGB"), Image.open(REPO / fx["wrist"]).convert("RGB")]

ref_ids = None
ids_file = REPO / "data/cache/exp002" / f"{a.condition}_input_ids.json"
ids_file.parent.mkdir(parents=True, exist_ok=True)
if ids_file.exists():
    ref_ids = json.loads(ids_file.read_text())

for m in stages:
    spec = cfg["models"][m]
    d = REPO / cfg["activations"]["out"].format(model=m); d.mkdir(parents=True, exist_ok=True)
    f = d / f"{a.condition}_{a.dtype}.safetensors"
    if f.exists():
        print(f"{m}: cached {f.name}"); continue
    assert ladder.free_gb() > cfg["disk_guard_gb"]
    model, _ = ladder.load_model(m, spec, dtype=getattr(torch, a.dtype), device=cfg["device"])
    proc = ladder.load_processor(spec)
    L = len(ladder.get_module(model, spec["blocks"]))
    last = np.zeros((len(items), L, 2560), dtype=np.float32); mean = np.zeros_like(last)
    infos, ids_all = [], []
    t0 = time.time()
    if a.condition == "R" and r_texts is None:
        assert m == "act2_libero", "R prompts are built by MolmoAct2-LIBERO's builder; run it first"
        mod = sys.modules[type(model).__module__]
        stats = model._get_robot_stats(); tag = stats.validate_tag("libero"); meta = stats.get_metadata(tag)
        state_str = mod._build_discrete_state_string(np.asarray(stats.normalize_state(r_state, tag), dtype=np.float32),
                                                     int(model.config.num_state_tokens))
        r_tasks = [mod._normalize_question_text(it["text"]) for it in items]
        r_texts = [mod._build_robot_text(task=t, style="robot_action", discrete_state_string=state_str,
                                         setup_type=str(meta.get("setup_type", "") or ""),
                                         control_mode=str(meta.get("control_mode", "") or ""),
                                         add_setup_tokens=bool(model.config.add_setup_tokens),
                                         add_control_tokens=bool(model.config.add_control_tokens),
                                         num_images=model._count_images(r_images)) for t in r_tasks]
        # input check: ids predict_action builds itself (recorded via a processor wrapper) == ours, for 3 items
        class _Rec:
            def __init__(self, p): self.p, self.calls = p, []
            def __call__(self, *args, **kw):
                o = self.p(*args, **kw); self.calls.append(o["input_ids"][0].tolist()); return o
            def __getattr__(self, k): return getattr(self.p, k)
        chk = []
        blocks = ladder.get_module(model, spec["blocks"]); grab = {}
        for i in [0, len(items) // 2, len(items) - 1]:
            rec = _Rec(proc)
            def _g(_m, _a, o):   # returns None (a returned value would replace the block output)
                if "h" not in grab:
                    grab["h"] = (o[0] if isinstance(o, tuple) else o)[0].detach().float().clone()
            h = blocks[-1].register_forward_hook(_g)
            grab.clear()
            with torch.inference_mode(), torch.autocast("cuda", dtype=getattr(torch, a.dtype)):
                model.predict_action(processor=rec, images=r_images, task=items[i]["text"], state=r_state, norm_tag="libero",
                                     inference_action_mode="continuous", enable_depth_reasoning=False,
                                     normalize_language=True, enable_cuda_graph=False,
                                     generator=torch.Generator("cuda").manual_seed(0))
            h.remove()
            ours = proc(text=r_texts[i], images=r_images, return_tensors="pt")
            outs, _, _ = ladder.capture(model, spec, dict(ours), cfg["device"])
            pa = grab["h"]; n = min(pa.shape[0], outs[-1].shape[0])
            chk.append({"item": i, "ids_equal": rec.calls[0] == ours["input_ids"][0].tolist(),
                        "n_tokens": len(rec.calls[0]), "block35_prefix_max_abs_diff_report_only": float((pa[:n] - outs[-1][:n].float()).abs().max())})
        print("R input check:", chk, flush=True)
        (REPO / "data/cache/exp002").mkdir(parents=True, exist_ok=True)
        json.dump({"source": r_src, "state": r_state.tolist(), "check": chk}, open(REPO / "data/cache/exp002/R_meta.json", "w"))
        ladder.append_run_meta(cfg, f"02_activations_R_input_check_{a.dtype}", {"scene": r_src, "check": chk})
        if not all(c["ids_equal"] for c in chk):
            print("STOP: predict_action input ids differ from ours in condition R"); sys.exit(5)
    for i, it in enumerate(items):
        if a.condition == "R":
            text = r_texts[i]; task_text = r_tasks[i]
            enc = proc(text=text, images=r_images, return_tensors="pt")
            tok = proc.tokenizer
            et = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            assert text.count(task_text) == 1
            s0 = text.index(task_text); s1 = s0 + len(task_text)
            span = [j for j, (x, y) in enumerate(et["offset_mapping"]) if x < s1 and y > s0 and y > x]
            ids = enc["input_ids"][0].tolist()
            shift = len(ids) - len(et["input_ids"])
            assert ids[span[0] + shift:] == et["input_ids"][span[0]:], "request tokens misaligned after image expansion"
            info = {"n_tokens": len(ids), "instr_first_index": span[0] + shift, "last_instr_index": span[-1] + shift,
                    "last_index": len(ids) - 1}
            # full ids (images included) must match across stages: same text, same images
        elif a.condition == "T":
            enc, info = ladder.encode_templated(proc.tokenizer, texts[i], it["text"])
            ids = enc["input_ids"][0].tolist()
        else:
            # T-img: the stage's own processor with both fixture images; same template content for all stages
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": it["text"]}]}]
            text = er_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = proc(text=text, images=fixture, return_tensors="pt")
            tok = proc.tokenizer
            et = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            s0 = text.index(it["text"]); s1 = s0 + len(it["text"])
            span = [j for j, (x, y) in enumerate(et["offset_mapping"]) if x < s1 and y > s0 and y > x]
            ids = enc["input_ids"][0].tolist()
            shift = len(ids) - len(et["input_ids"])
            assert ids[span[0] + shift:] == et["input_ids"][span[0]:], "request tokens misaligned after image expansion"
            info = {"n_tokens": len(ids), "instr_first_index": span[0] + shift, "last_instr_index": span[-1] + shift,
                    "last_index": len(ids) - 1}
            ids = ids[info["instr_first_index"]:]          # compare text part only across stages
        ids_all.append(ids)
        try:
            outs, _, _ = ladder.capture(model, spec, dict(enc), cfg["device"])
        except Exception:
            tb = traceback.format_exc()
            (ladder.results_dir(cfg) / f"activations_failure_{m}_{a.condition}.txt").write_text(tb)
            print(f"STOP: {m} forward failed in condition {a.condition}: {tb.splitlines()[-1]}"); sys.exit(3)
        H = torch.stack(outs).float()                     # (L, seq, d)
        last[i] = H[:, info["last_index"]].cpu().numpy()
        mean[i] = H[:, info["instr_first_index"]: info["last_instr_index"] + 1].mean(1).cpu().numpy()
        infos.append({"id": it["id"], **{k: info[k] for k in ("n_tokens", "instr_first_index", "last_instr_index", "last_index")}})
    if ref_ids is None:
        ref_ids = ids_all; ids_file.write_text(json.dumps(ids_all))
    same = ids_all == ref_ids
    if not same:
        print(f"STOP: {m} input ids differ from the reference stage in condition {a.condition}"); sys.exit(4)
    save_file({"last": torch.from_numpy(last), "instr_mean": torch.from_numpy(mean)}, str(f))
    (d / f"{a.condition}_{a.dtype}.json").write_text(json.dumps({"ids": [it["id"] for it in items], "tokens": infos,
                                                                  "model": f'{spec["id"]}@{spec["revision"]}'}) + "\n")
    ladder.append_run_meta(cfg, f"02_activations_{m}_{a.condition}_{a.dtype}",
                           {"n": len(items), "layers": L, "ids_identical_to_reference": same,
                            "wall_s": round(time.time() - t0, 1), "file": str(f)})
    print(f"{m}: {len(items)} prompts, {L} layers, {time.time() - t0:.0f}s, ids identical: {same}", flush=True)
    del model; torch.cuda.empty_cache()
