# EXP-000 sanity checks

Written by `scripts/exp000/08_sanity_summary.py` from the result files named.
`pass` is empty where the card asks for a report only.

| check | expectation | value | pass | file |
|---|---|---|---|---|
| self-diff exactly 0 (molmo2_er, act2; all 36 blocks, every tensor, ln_f) | max == 0 | 0 | yes | `weight_diff.csv` |
| permuted reference (median over layers) | ≈ √2 ≈ 1.414 (plan §6) | 1.37714 |  | `lineage.csv` |
| random-init reference N(0, 0.02) (median over layers) | report | 1.29903 |  | `lineage.csv` |
| lineage rule on all 4 adjacent pairs (A3) | ratio to permuted < 0.8 | {"qwen3_instruct\|molmo2_er": 0.068, "molmo2_er\|act2_pretrain": 0.0719, "act2_pretrain\|act2": 0.0407, "act2\|act2_libero": 0.0396} | yes | `lineage.csv` |
| swapped ff_proj order (Qwen key map) vs correct map | correct map clearly lower | {"correct_median": 0.0937062, "swapped_median": 0.97714, "ratio": 10.42769848739998, "layers_where_swapped_worse": "36/36"} | yes | `lineage.csv, weight_diff.csv` |
| hook vs output_hidden_states (5 models × 3 prompts) | hook[i]=hs[i+1] (i≤34), pre0=hs[0], ln_f(hook35)=hs[36] exactly; hook35≠hs36 | {"hook35_vs_hs36": 27257.4, "hook_i_vs_hs_i+1": 0.0, "lnf_hook35_vs_hs36": 0.0, "pre0_vs_hs0": 0.0, "hook35_vs_hs36_min": 1152.59} | yes | `hook_check.csv, hook_offset.md` |
| bf16 vs fp32 forward, act2, prompt 0 (report only) | report, no threshold | {"median_token_rel_range": [0.0153669, 0.0476392], "last_instr_token_rel_range": [0.00623309, 0.0254945], "max_token_rel_range": [0.145572, 1.02331], "argmax_tokens": ["<im_patch>"]} |  | `dtype_check.csv` |
| action chunk determinism (two runs, same seed), runs a and b | identical | {"a_readme": [true, 0.0, [1, 10, 7]], "b_prompt0": [true, 0.0, [1, 10, 7]]} | yes | `action_chunk.json` |
