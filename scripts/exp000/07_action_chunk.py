"""EXP-000 step 7 (G0b): one action chunk from act2_libero; shape, dtype, wall time, determinism.

Two input sets (plan §6 step 7): (a) README task exactly, (b) prompt 0. Each runs `repeats`
times with a freshly seeded CUDA generator. bf16 via the README path
(inference_mode + autocast). No remote-code patches: on failure, record and stop.
"""
import argparse
import hashlib
import json
import sys
import time
import traceback

import numpy as np
import torch
from PIL import Image

from knr.ladder import REPO, append_run_meta, load_config, results_dir, snapshot_path


def write_patches_section(out, text):
    p = out / "patches.md"
    head = "## Step 7 (act2_libero predict_action)"
    body = p.read_text() if p.exists() else "# EXP-000 patches to remote code\n\n"
    if head in body:
        body = body.split(head)[0].rstrip() + "\n\n"
    p.write_text(body + head + "\n\n" + text.strip() + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    ac = cfg["action_chunk"]
    spec = cfg["models"][ac["model"]]
    out = results_dir(cfg)
    snap = snapshot_path(spec)

    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = getattr(torch, ac["dtype"])
    torch.manual_seed(cfg["seed"])
    # tokenizer_config.json ships `extra_special_tokens` as a list (transformers 5.x format);
    # transformers 4.57 expects a dict and crashes. Upstream allenai/molmoact2@6070080
    # examples/droid/host_server_droid.py:145 passes extra_special_tokens={} (call argument,
    # no code change). The tokens stay registered via tokenizer.json; verified below.
    processor = AutoProcessor.from_pretrained(snap, trust_remote_code=True, extra_special_tokens={})
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(snap, trust_remote_code=True, dtype=dtype).to(cfg["device"]).eval()
    load_s = time.time() - t0
    mod = sys.modules[type(model).__module__]
    tok = processor.tokenizer
    id_checks = {}
    for attr, token in [("image_patch_id", "<im_patch>"), ("image_start_token_id", "<im_start>"),
                        ("image_end_token_id", "<im_end>"), ("image_col_id", "<im_col>"),
                        ("action_output_token_id", mod.ACTION_OUTPUT_TOKEN),
                        ("state_start_token_id", mod.STATE_START_TOKEN), ("state_end_token_id", mod.STATE_END_TOKEN)]:
        got = tok.convert_tokens_to_ids(token)
        single = tok(token, add_special_tokens=False)["input_ids"]
        id_checks[token] = {"config": getattr(model.config, attr), "tokenizer": got, "encodes_as": single}
    ok = all(v["config"] == v["tokenizer"] and v["encodes_as"] == [v["config"]] for v in id_checks.values())
    print("special-token id check:", "OK" if ok else id_checks)
    if not ok:
        (out / "action_chunk_token_check.json").write_text(json.dumps(id_checks, indent=2) + "\n")
        print("STOP: special-token ids differ from config")
        sys.exit(5)

    fx = cfg["fixture"]
    paths = [REPO / fx["image"], REPO / fx["wrist_image"]]
    images = [Image.open(p).convert("RGB") for p in paths]
    shas = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    state = np.asarray(ac["state"], dtype=np.float32)

    stats = model._get_robot_stats()
    tag = stats.validate_tag(ac["norm_tag"])
    meta = stats.get_metadata(tag)
    amin = np.asarray(meta["action_stats"]["min"], dtype=np.float32)
    amax = np.asarray(meta["action_stats"]["max"], dtype=np.float32)

    runs = {}
    for run_name, rspec in ac["runs"].items():
        task = rspec if isinstance(rspec, str) else cfg["prompts"][rspec["prompt_id"]]
        # Rebuild the prompt exactly as predict_action does (same helpers, same arguments).
        norm_state = np.asarray(stats.normalize_state(state, tag), dtype=np.float32)
        state_str = mod._build_discrete_state_string(norm_state, int(model.config.num_state_tokens))
        task_text = mod._normalize_question_text(task) if ac["normalize_language"] else task
        prompt = mod._build_robot_text(
            task=task_text, style="robot_action", discrete_state_string=state_str,
            setup_type=str(meta.get("setup_type", "") or ""), control_mode=str(meta.get("control_mode", "") or ""),
            add_setup_tokens=bool(model.config.add_setup_tokens),
            add_control_tokens=bool(model.config.add_control_tokens),
            num_images=model._count_images(images))
        n_tokens = int(processor(text=prompt, images=images, return_tensors="pt")["input_ids"].shape[1])

        calls = []
        for rep in range(ac["repeats"]):
            gen = torch.Generator(device=cfg["device"]).manual_seed(ac["seed"])
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.time()
            try:
                with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
                    o = model.predict_action(
                        processor=processor, images=images, task=task, state=state, norm_tag=ac["norm_tag"],
                        inference_action_mode=ac["inference_action_mode"],
                        enable_depth_reasoning=ac["enable_depth_reasoning"], num_steps=ac["num_steps"],
                        normalize_language=ac["normalize_language"], enable_cuda_graph=ac["enable_cuda_graph"],
                        generator=gen)
            except Exception:
                tb = traceback.format_exc()
                write_patches_section(out, "predict_action FAILED without patches; no patch applied (stop and ask).\n\n```\n" + tb[-3000:] + "\n```")
                print("STOP: predict_action failed; see results/EXP-000/patches.md")
                print(tb.splitlines()[-1])
                sys.exit(4)
            torch.cuda.synchronize()
            dt = time.time() - t
            a = o.actions.detach().float().cpu().numpy()
            calls.append({"wall_s": round(dt, 3), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                          "actions": a, "out_dtype": str(o.actions.dtype), "shape": list(o.actions.shape),
                          "generated_token_ids_is_none": o.generated_token_ids is None,
                          "depth_bins_is_none": o.depth_bins is None})
        a0, a1 = calls[0]["actions"], calls[1]["actions"]
        flat = a0.reshape(-1, a0.shape[-1])
        inside = ((flat >= amin) & (flat <= amax))
        runs[run_name] = {
            "task_input": task, "task_after_normalization": task_text,
            "prompt": prompt, "prompt_n_tokens_incl_image_tokens": n_tokens,
            "shape": calls[0]["shape"], "dtype": calls[0]["out_dtype"],
            "wall_time_s_per_call": [c["wall_s"] for c in calls],
            "peak_vram_gb_per_call": [c["peak_vram_gb"] for c in calls],
            "same_seed_runs_exactly_equal": bool(np.array_equal(a0, a1)),
            "same_seed_runs_max_abs_diff": float(np.max(np.abs(a0 - a1))),
            "generated_token_ids_is_none": calls[0]["generated_token_ids_is_none"],
            "depth_bins_is_none": calls[0]["depth_bins_is_none"],
            "inside_norm_stats_minmax_per_dim_fraction": inside.mean(axis=0).round(3).tolist(),
            "actions_run0": a0.tolist(),
        }

    res = {
        "model": f"{spec['id']}@{spec['revision']}",
        "model_dtype": ac["dtype"], "autocast": ac["dtype"], "inference_mode": True,
        "load_time_s": round(load_s, 1),
        "settings": {k: ac[k] for k in ("norm_tag", "inference_action_mode", "enable_depth_reasoning", "num_steps",
                                         "normalize_language", "enable_cuda_graph", "seed", "repeats")},
        "enable_cuda_graph_note": "False on purpose (README default True): avoids graph-capture warm-up in wall time and a second execution path.",
        "images": [{"path": str(p.relative_to(REPO)), "sha256": s} for p, s in zip(paths, shas)],
        "state": ac["state"],
        "norm_stats_action_min": amin.tolist(), "norm_stats_action_max": amax.tolist(),
        "readme_reference_values": "none: the README shows the call but no expected action values, so run a_readme can only check that the call runs, the output shape and robot-scale range.",
        "processor_kwargs": {"extra_special_tokens": {}},
        "special_token_id_check": id_checks,
        "runs": runs,
    }
    (out / "action_chunk.json").write_text(json.dumps(res, indent=2) + "\n")
    write_patches_section(out, "No remote-code patches. predict_action ran on the pinned remote code unchanged "
                          "(bf16 weights, inference_mode + autocast(bf16), as in the README).\n\n"
                          "- Call argument: `AutoProcessor.from_pretrained(..., extra_special_tokens={})`, because "
                          "`tokenizer_config.json` stores `extra_special_tokens` as a list (transformers 5.x format) "
                          "and 4.57.6 expects a dict (`tokenization_utils_base.py:1210`). Same argument as upstream "
                          "`allenai/molmoact2@6070080` `examples/droid/host_server_droid.py:145`. Special-token ids "
                          "checked against config: see `action_chunk.json` `special_token_id_check`.\n"
                          "- Upstream's two bf16 code patches (trajectory dtype, `_to_array` cast) are already present "
                          "in the pinned revision (`modeling_molmoact2.py:879-880`, `:3239`); upstream's input-cast "
                          "instance patch was not used (autocast path).")
    append_run_meta(cfg, "step7_action_chunk")
    for k, r in runs.items():
        print(f"{k}: shape={r['shape']} dtype={r['dtype']} wall={r['wall_time_s_per_call']} "
              f"vram={r['peak_vram_gb_per_call']} equal={r['same_seed_runs_exactly_equal']} "
              f"maxdiff={r['same_seed_runs_max_abs_diff']:.3g} tokens={r['prompt_n_tokens_incl_image_tokens']}")


if __name__ == "__main__":
    main()
