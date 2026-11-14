"""EXP-000 step 3: residual-stream L2 norm at the last instruction token, every block, every model.

Health check, not a stage comparison (templates and image prefixes differ across models).
"""
import argparse
import csv
import gc
import json

import torch
from PIL import Image

from knr.ladder import (REPO, append_run_meta, build_inputs, capture, load_config, load_model,
                        load_processor, results_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    out = results_dir(cfg)
    dev = cfg["device"]
    img = Image.open(REPO / cfg["fixture"]["image"]).convert("RGB")
    rows, tokinfo = [], {}
    for name, spec in cfg["models"].items():
        proc = load_processor(spec)
        model, _ = load_model(name, spec, dtype=getattr(torch, cfg["dtype"]), device=dev,
                              report_dir=out / "models" / name)
        for pid, prompt in enumerate(cfg["prompts"]):
            inputs, info = build_inputs(spec, proc, prompt, img)
            outs, _, _ = capture(model, spec, inputs, dev)
            j = info["last_instr_index"]
            for layer, h in enumerate(outs):
                rows.append([name, pid, layer, j, info["last_instr_token"],
                             f"{float(h[j].float().norm()):.6g}"])
            tokinfo[f"{name}/{pid}"] = {k: v for k, v in info.items() if k != "templated_text"} | {
                "templated_text": info["templated_text"]}
        print(f"{name:15s} last-token norms L0={rows[-36][5]} L17={rows[-19][5]} L35={rows[-1][5]} "
              f"(prompt 2, token {rows[-1][4]!r})", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    with open(out / "norms.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "prompt_id", "layer", "token_index", "token_text", "l2_norm"])
        w.writerows(rows)
    (out / "norms_tokens.json").write_text(json.dumps(tokinfo, indent=2) + "\n")
    append_run_meta(cfg, "step3_norms")


if __name__ == "__main__":
    main()
