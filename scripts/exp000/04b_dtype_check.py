"""EXP-000 control: bf16 vs fp32 forward, act2, prompt 0. Report only (no threshold)."""
import argparse
import csv
import gc

import torch
from PIL import Image

from knr.ladder import (REPO, append_run_meta, build_inputs, capture, load_config, load_model,
                        load_processor, results_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    dc = cfg["dtype_check"]
    out = results_dir(cfg)
    dev = cfg["device"]
    spec = cfg["models"][dc["model"]]
    img = Image.open(REPO / cfg["fixture"]["image"]).convert("RGB")
    proc = load_processor(spec)
    inputs, info = build_inputs(spec, proc, cfg["prompts"][dc["prompt_id"]], img)
    ids = inputs["input_ids"][0].tolist()
    tok = proc.tokenizer
    j = info["last_instr_index"]
    acts = {}
    for dt in dc["dtypes"]:
        model, _ = load_model(dc["model"], spec, dtype=getattr(torch, dt), device=dev)
        outs, _, _ = capture(model, spec, inputs, dev)
        acts[dt] = [o.float().cpu() for o in outs]
        del model
        gc.collect()
        torch.cuda.empty_cache()
    lo, hi = acts[dc["dtypes"][0]], acts[dc["dtypes"][1]]   # bf16, fp32 (reference)
    rows = []
    for i, (a, b) in enumerate(zip(lo, hi)):
        rel = (a - b).norm(dim=-1) / b.norm(dim=-1)        # per-token relative L2 diff
        k = int(rel.argmax())
        rows.append([dc["model"], dc["prompt_id"], i, f"{float(rel.max()):.6g}", k, tok.decode([ids[k]]),
                     f"{float(b[k].norm()):.6g}", f"{float(rel.median()):.6g}",
                     f"{float(rel[j]):.6g}", f"{float((a - b).abs().max()):.6g}"])
    with open(out / "dtype_check.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "prompt_id", "layer", "max_token_rel_l2_diff", "argmax_token_index",
                    "argmax_token_text", "argmax_token_fp32_norm", "median_token_rel_l2_diff",
                    "last_instr_token_rel_l2_diff", "max_abs_diff"])
        w.writerows(rows)
    append_run_meta(cfg, "control_dtype_check", {"reference": dc["dtypes"][1], "last_instr_index": j})
    for r in rows[::7] + [rows[-1]]:
        print(f"layer {r[2]:2d}  max_rel={r[3]} at token {r[4]} {r[5]!r} (fp32 norm {r[6]})  median_rel={r[7]}  last_tok_rel={r[8]}")


if __name__ == "__main__":
    main()
