"""EXP-000 step 4: block-output hooks vs output_hidden_states, every model and prompt.

Predicted (Molmo code, and checked for Qwen too): hs[0] = block-0 input (embeddings),
hs[i+1] = block i output for i = 0..34, hs[36] = final_norm(block 35 output).
Each check is the max abs diff over all tokens and features, same dtype (bf16), no casting.
"""
import argparse
import csv
import gc

import torch
from PIL import Image

from knr.ladder import (REPO, append_run_meta, build_inputs, capture, final_norm_path, get_module,
                        load_config, load_model, load_processor, results_dir)


def mad(a, b):
    return float((a.float() - b.float()).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    out = results_dir(cfg)
    dev = cfg["device"]
    img = Image.open(REPO / cfg["fixture"]["image"]).convert("RGB")
    rows, summary = [], {}
    for name, spec in cfg["models"].items():
        proc = load_processor(spec)
        model, _ = load_model(name, spec, dtype=getattr(torch, cfg["dtype"]), device=dev)
        ln_f = get_module(model, final_norm_path(spec))
        worst = {"hook_i_vs_hs_i+1": 0.0, "pre0_vs_hs0": 0.0, "lnf_hook35_vs_hs36": 0.0,
                 "hook35_vs_hs36": float("inf")}
        for pid, prompt in enumerate(cfg["prompts"]):
            inputs, _ = build_inputs(spec, proc, prompt, img)
            outs, pre0, hs = capture(model, spec, inputs, dev, output_hidden_states=True)
            assert len(hs) == len(outs) + 1, (len(hs), len(outs))
            for i in range(len(outs) - 1):
                d = mad(outs[i], hs[i + 1])
                rows.append([name, pid, "hook_i_vs_hs_i+1", i, f"{d:.6g}"])
                worst["hook_i_vs_hs_i+1"] = max(worst["hook_i_vs_hs_i+1"], d)
            d0 = mad(pre0, hs[0])
            with torch.inference_mode():
                normed = ln_f(outs[-1].unsqueeze(0))[0]
            d1 = mad(normed, hs[-1])
            d2 = mad(outs[-1], hs[-1])
            rows += [[name, pid, "pre0_vs_hs0", 0, f"{d0:.6g}"],
                     [name, pid, "lnf_hook35_vs_hs36", 35, f"{d1:.6g}"],
                     [name, pid, "hook35_vs_hs36", 35, f"{d2:.6g}"]]
            worst["pre0_vs_hs0"] = max(worst["pre0_vs_hs0"], d0)
            worst["lnf_hook35_vs_hs36"] = max(worst["lnf_hook35_vs_hs36"], d1)
            worst["hook35_vs_hs36"] = min(worst["hook35_vs_hs36"], d2)
        summary[name] = worst
        print(f"{name:15s} " + " ".join(f"{k}={v:.3g}" for k, v in worst.items()), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    with open(out / "hook_check.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "prompt_id", "check", "layer", "max_abs_diff"])
        w.writerows(rows)
    md = ["# EXP-000 step 4: hook vs output_hidden_states offset", "",
          "Written by `scripts/exp000/04_hook_check.py`; per-row values in `hook_check.csv`.",
          "Max abs diff over all tokens and features, bf16, 3 prompts; worst case per model shown",
          "(for `hook35_vs_hs36` the smallest value, since it is expected to be nonzero).", "",
          "| model | hook[i] vs hs[i+1], i=0..34 (max) | block-0 input vs hs[0] (max) | final_norm(hook[35]) vs hs[36] (max) | hook[35] vs hs[36] (min) |",
          "|---|---|---|---|---|"]
    md += [f"| {n} | {s['hook_i_vs_hs_i+1']:.3g} | {s['pre0_vs_hs0']:.3g} | {s['lnf_hook35_vs_hs36']:.3g} | {s['hook35_vs_hs36']:.3g} |"
           for n, s in summary.items()]
    ok = all(s["hook_i_vs_hs_i+1"] == 0 and s["pre0_vs_hs0"] == 0 and s["lnf_hook35_vs_hs36"] == 0
             and s["hook35_vs_hs36"] > 0 for s in summary.values())
    md += ["", f"**Offset as predicted on all models: {'YES' if ok else 'NO (see table)'}**: "
           "hs[0] = embeddings (block-0 input); hs[i+1] = output of block i for i = 0..34; "
           "hs[36] = final norm applied to block 35's output. All 36 hook outputs are pre-final-norm; "
           "layer index is 0-based from the first decoder block."]
    (out / "hook_offset.md").write_text("\n".join(md) + "\n")
    append_run_meta(cfg, "step4_hook_check", {"offset_as_predicted": ok})


if __name__ == "__main__":
    main()
