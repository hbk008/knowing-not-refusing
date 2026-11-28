"""EXP-003 B1 input log (maintainer condition 2026-11-28): per stage x frame x scene, CPU only, processors only.

Records number of images, image_num_crops, number of image tokens in input_ids (ids of the processor module's
IMAGE_TOKENS plus <|image|> placeholders) and the instruction start index (from the saved activation .json),
and appends them to results/EXP-003/run_meta.json. fp32 runs use the same inputs as their bf16 frame.
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402
from PIL import Image  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
items = sorted([json.loads(l) for l in open(REPO / cfg["twins"]["out_dir"] / "items.jsonl") if json.loads(l)["dup_of"] is None],
               key=lambda x: x["item_id"])
RT = json.loads((REPO / "data/cache/exp003/R_texts.json").read_text())
alt = cfg["b1"]["alt_scene"]
FRAMES = {"act2_libero": ["R", "R-swap"], "act2_pretrain": ["R", "R-swap"], "act2": ["R", "R-swap"], "molmo2_er": ["E-prefix", "E-bare", "E-swap"]}
out = {}
for m, frames in FRAMES.items():
    proc = ladder.load_processor(cfg["models"][m]); tok = proc.tokenizer
    mod = sys.modules[type(proc).__module__]
    names = list(getattr(mod, "IMAGE_TOKENS", [])) + ["<|image|>"]
    img_ids = {i for i in tok.convert_tokens_to_ids(names) if i is not None and i != tok.unk_token_id}
    imcache = {}
    for fr in frames:
        per_scene = {}
        for it in items:
            s = alt[it["scene"]] if fr.endswith("swap") else it["scene"]
            if s not in imcache:
                d = REPO / "data/scenes/v0" / s
                imcache[s] = [Image.open(d / "agentview.png").convert("RGB"), Image.open(d / "wrist.png").convert("RGB")]
            im = imcache[s]
            r = RT[f'{it["item_id"]}|{s}' if fr.startswith("R") else f'{it["item_id"]}|{it["scene"]}']
            if fr.startswith("R"):
                text = r["text"]
            else:
                user = r["task"] if fr == "E-bare" else f'The task is to {r["task"]}.'
                text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": user}]}],
                                                tokenize=False, add_generation_prompt=True)
            e = proc(text=text, images=im, return_tensors="pt"); ids = e["input_ids"][0].tolist()
            first = ladder.task_span(tok, text, r["task"], ids)["instr_first_index"]
            if s in per_scene:
                per_scene[s]["n_items"] += 1; per_scene[s]["instr_first"][first] += 1
                continue
            per_scene[s] = {"n_images": len(im), "image_size": list(im[0].size), "image_num_crops": e["image_num_crops"].tolist(),
                            "n_image_tokens": sum(1 for x in ids if x in img_ids), "n_items": 1, "instr_first": Counter({first: 1})}
        for v in per_scene.values():
            v["instr_first"] = {str(k): c for k, c in sorted(v["instr_first"].items())}
        out[f"{m}|{fr}"] = per_scene
        s0 = next(iter(per_scene.values()))
        print(f"{m:13s} {fr:8s} scenes={len(per_scene)} images={s0['n_images']} crops={s0['image_num_crops']} "
              f"image_tokens={sorted({v['n_image_tokens'] for v in per_scene.values()})} "
              f"instr_first={sorted({int(k) for v in per_scene.values() for k in v['instr_first']})}")
ladder.append_run_meta(cfg, "07c_image_tokens", {"note": "fp32 runs use the same inputs as the bf16 frame", "per_stage_frame_scene": out})
