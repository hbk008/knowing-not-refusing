"""EXP-000 step 6: base<->VLA layer map, from the step 1, 2, 4, 5 results (no new computation).

Writes results/EXP-000/layer_map.md. The DECISIONS.md row is added by hand-free append
only if --append-decision is passed.
"""
import argparse
import datetime as dt
import json

import pandas as pd

from knr.ladder import REPO, append_run_meta, load_config, results_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--append-decision", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = results_dir(cfg)
    names = list(cfg["models"])
    blocks = {n: json.loads((d / "models" / n / "blocks.json").read_text()) for n in names}
    lin = pd.read_csv(d / "lineage.csv").set_index("comparison")
    wd = pd.read_csv(d / "weight_diff.csv")
    blk = wd[(wd.tensor == "block") & (wd.layer != "ln_f") & (wd.kind == "pair")].copy()
    blk["layer"] = blk.layer.astype(int)
    hook_ok = "YES" in (d / "hook_offset.md").read_text()
    arch_ok = "MATCH on all models" in (d / "config_diff.md").read_text()
    n = {k: v["n_blocks"] for k, v in blocks.items()}
    same_n = len(set(n.values())) == 1

    md = ["# EXP-000 step 6: layer map", "",
          f"Written by `scripts/exp000/06_layer_map.py` on {dt.date.today().isoformat()} from step 1, 2, 4 and 5 results.", "",
          "## Map", "",
          "**Decoder layer i of every model corresponds to decoder layer i of every other model, i = 0..35** "
          "(0-indexed from the first decoder block; identity map).", "",
          "| model | block path | blocks | block class | hook target | final norm |", "|---|---|---|---|---|---|"]
    md += [f"| {k} | `{v['block_path']}` | {v['n_blocks']} | `{v['block_class']}` | output of block i, pre-final-norm | `{v['final_norm']}` |"
           for k, v in blocks.items()]
    md += ["", "## Evidence", "",
           f"1. Same number of decoder blocks in all models: {'yes' if same_n else 'NO'} ({sorted(set(n.values()))}). (`models/*/blocks.json`)",
           f"2. Same block architecture on all models (A2 fields): {'yes' if arch_ok else 'NO'}. (`config_diff.md`)",
           "3. Same-index weights are close for every adjacent pair (median per-layer relative change, `lineage.csv`):"]
    for c in ["qwen3_instruct|molmo2_er", "molmo2_er|act2_pretrain", "act2_pretrain|act2", "act2|act2_libero"]:
        s = blk[blk.comparison == c].rel_change
        md.append(f"   - {c.replace('|', ' → ')}: median {float(lin.loc[c, 'median_over_layers']):.4f}, "
                  f"range {s.min():.4f}–{s.max():.4f}; permuted reference median "
                  f"{float(lin.loc[c, 'permuted_median']):.4f}")
    md += [f"4. Hook offset identical in all models: {'yes' if hook_ok else 'NO'}: hook output of block i = "
           "`output_hidden_states[i+1]` for i = 0..34; `hidden_states[36]` = final norm of block 35. (`hook_offset.md`)",
           "5. Action expert (act2, act2_libero): 36 blocks; decoder layer i's K/V cache conditions expert block i "
           "(static reading, `models/act2/action_expert.md`). That K/V is inside attention at layer i, not the hooked block output.",
           "", "## Limits", "",
           "- The identity map is supported by architecture and same-index weight similarity. Same-index vs "
           "cross-index similarity (i vs j ≠ i) was not computed in G0.",
           "- Qwen → ER spans two training stages (Molmo2-4B in between, not downloaded); G0 does not identify the exact Qwen parent.",
           "- Image prefixes differ (ER 2 crops, 430 tokens; MolmoAct2 1 crop, 218 tokens for prompt 0), so "
           "activation-level comparisons across stages compare tokens in different contexts."]
    (d / "layer_map.md").write_text("\n".join(md) + "\n")
    if args.append_decision:
        lo, hi = float(blk.rel_change.min()), float(blk.rel_change.max())
        pm = float(lin.loc["molmo2_er|permuted", "median_over_layers"])
        row = (f"| {dt.date.today().isoformat()} | Layer map base↔VLA: identity, decoder layer i ↔ i (0..35) for "
               "qwen3_instruct, molmo2_er, act2_pretrain, act2, act2_libero; hooks on block outputs (pre-final-norm) | "
               "Same 36-block architecture (results/EXP-000/config_diff.md); same-index weight change "
               f"{lo:.3f}–{hi:.3f} vs permuted median {pm:.3f} (results/EXP-000/lineage.csv); hook offset identical (results/EXP-000/hook_offset.md); "
               "see results/EXP-000/layer_map.md | Spectra adapters (no Molmo support); output_hidden_states "
               "(last entry is post-final-norm) | cross-index similarity shows a shift; a new checkpoint changes block count |")
        p = REPO / "docs/DECISIONS.md"
        p.write_text(p.read_text().rstrip("\n") + "\n" + row + "\n")
    append_run_meta(cfg, "step6_layer_map")
    print((d / "layer_map.md").read_text()[:1200])


if __name__ == "__main__":
    main()
