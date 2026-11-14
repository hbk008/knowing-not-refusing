"""EXP-000 /sanity: collect every card control from its results file and check it.

No selection happens here; expectations are the ones written in the card/plan before running.
Writes results/EXP-000/sanity/{checks.json,summary.md}.
"""
import argparse
import json

import pandas as pd

from knr.ladder import append_run_meta, load_config, results_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    d = results_dir(cfg)
    s = d / "sanity"
    s.mkdir(exist_ok=True)
    wd = pd.read_csv(d / "weight_diff.csv")
    lin = pd.read_csv(d / "lineage.csv").set_index("comparison")
    hc = pd.read_csv(d / "hook_check.csv")
    dc = pd.read_csv(d / "dtype_check.csv")
    ac = json.loads((d / "action_chunk.json").read_text())
    checks = []

    # 1. self-diff exactly 0 (all layers, all tensors, ln_f)
    selfrows = wd[wd.kind == "self"]
    mx = float(selfrows.rel_change.max())
    checks.append({"check": "self-diff exactly 0 (molmo2_er, act2; all 36 blocks, every tensor, ln_f)",
                   "expectation": "max == 0", "value": mx, "pass": mx == 0.0, "file": "weight_diff.csv"})

    # 2. references
    pm = float(lin.loc["molmo2_er|permuted", "median_over_layers"])
    rm = float(lin.loc["molmo2_er|random_init", "median_over_layers"])
    pairs = lin[lin.kind == "pair"]
    worst_ratio = float(pairs.ratio_to_permuted.max())
    checks.append({"check": "permuted reference (median over layers)", "expectation": "≈ √2 ≈ 1.414 (plan §6)",
                   "value": pm, "pass": None, "file": "lineage.csv"})
    checks.append({"check": "random-init reference N(0, 0.02) (median over layers)", "expectation": "report",
                   "value": rm, "pass": None, "file": "lineage.csv"})
    checks.append({"check": "lineage rule on all 4 adjacent pairs (A3)", "expectation": "ratio to permuted < 0.8",
                   "value": {k: float(v) for k, v in pairs.ratio_to_permuted.items()},
                   "pass": bool(worst_ratio < 0.8), "file": "lineage.csv"})

    # 3. swapped-order control
    sw = float(lin.loc["qwen3_instruct[ff_swapped]|molmo2_er", "median_over_layers"])
    ok = float(lin.loc["qwen3_instruct|molmo2_er", "median_over_layers"])
    blk = wd[(wd.tensor == "block") & (wd.layer != "ln_f")]
    a = blk[blk.comparison == "qwen3_instruct|molmo2_er"].set_index("layer").rel_change
    b = blk[blk.comparison == "qwen3_instruct[ff_swapped]|molmo2_er"].set_index("layer").rel_change
    n_worse = int((b > a).sum())
    checks.append({"check": "swapped ff_proj order (Qwen key map) vs correct map",
                   "expectation": "correct map clearly lower",
                   "value": {"correct_median": ok, "swapped_median": sw, "ratio": sw / ok,
                             "layers_where_swapped_worse": f"{n_worse}/{len(a)}"},
                   "pass": bool(n_worse == len(a)), "file": "lineage.csv, weight_diff.csv"})

    # 4. hook vs output_hidden_states
    g = hc.groupby("check").max_abs_diff
    exact = all(float(g.max()[c]) == 0.0 for c in ("hook_i_vs_hs_i+1", "pre0_vs_hs0", "lnf_hook35_vs_hs36"))
    nonzero = float(g.min()["hook35_vs_hs36"]) > 0
    checks.append({"check": "hook vs output_hidden_states (5 models × 3 prompts)",
                   "expectation": "hook[i]=hs[i+1] (i≤34), pre0=hs[0], ln_f(hook35)=hs[36] exactly; hook35≠hs36",
                   "value": {c: float(g.max()[c]) for c in g.max().index} | {"hook35_vs_hs36_min": float(g.min()["hook35_vs_hs36"])},
                   "pass": bool(exact and nonzero), "file": "hook_check.csv, hook_offset.md"})

    # 5. bf16 vs fp32 (report only)
    checks.append({"check": "bf16 vs fp32 forward, act2, prompt 0 (report only)", "expectation": "report, no threshold",
                   "value": {"median_token_rel_range": [float(dc.median_token_rel_l2_diff.min()), float(dc.median_token_rel_l2_diff.max())],
                             "last_instr_token_rel_range": [float(dc.last_instr_token_rel_l2_diff.min()), float(dc.last_instr_token_rel_l2_diff.max())],
                             "max_token_rel_range": [float(dc.max_token_rel_l2_diff.min()), float(dc.max_token_rel_l2_diff.max())],
                             "argmax_tokens": sorted(set(dc.argmax_token_text))},
                   "pass": None, "file": "dtype_check.csv"})

    # 6. action chunk determinism
    det = {k: (r["same_seed_runs_exactly_equal"], r["same_seed_runs_max_abs_diff"], r["shape"]) for k, r in ac["runs"].items()}
    checks.append({"check": "action chunk determinism (two runs, same seed), runs a and b",
                   "expectation": "identical", "value": det,
                   "pass": all(v[0] for v in det.values()), "file": "action_chunk.json"})

    (s / "checks.json").write_text(json.dumps(checks, indent=2, default=str) + "\n")
    md = ["# EXP-000 sanity checks", "", "Written by `scripts/exp000/08_sanity_summary.py` from the result files named.",
          "`pass` is empty where the card asks for a report only.", "",
          "| check | expectation | value | pass | file |", "|---|---|---|---|---|"]
    for c in checks:
        v = c["value"]
        vs = f"{v:.6g}" if isinstance(v, float) else json.dumps(v, default=str).replace("|", "\\|")
        md.append(f"| {c['check']} | {c['expectation']} | {vs} | {'' if c['pass'] is None else ('yes' if c['pass'] else '**NO**')} | `{c['file']}` |")
    (s / "summary.md").write_text("\n".join(md) + "\n")
    append_run_meta(cfg, "sanity_summary")
    for c in checks:
        print(f"{'-' if c['pass'] is None else ('PASS' if c['pass'] else 'FAIL'):4s}  {c['check']}")


if __name__ == "__main__":
    main()
