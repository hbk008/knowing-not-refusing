# EXP-000 step 4: hook vs output_hidden_states offset

Written by `scripts/exp000/04_hook_check.py`; per-row values in `hook_check.csv`.
Max abs diff over all tokens and features, bf16, 3 prompts; worst case per model shown
(for `hook35_vs_hs36` the smallest value, since it is expected to be nonzero).

| model | hook[i] vs hs[i+1], i=0..34 (max) | block-0 input vs hs[0] (max) | final_norm(hook[35]) vs hs[36] (max) | hook[35] vs hs[36] (min) |
|---|---|---|---|---|
| qwen3_instruct | 0 | 0 | 0 | 1.15e+03 |
| molmo2_er | 0 | 0 | 0 | 2.73e+04 |
| act2_pretrain | 0 | 0 | 0 | 1.96e+04 |
| act2 | 0 | 0 | 0 | 1.87e+04 |
| act2_libero | 0 | 0 | 0 | 1.78e+04 |

**Offset as predicted on all models: YES**: hs[0] = embeddings (block-0 input); hs[i+1] = output of block i for i = 0..34; hs[36] = final norm applied to block 35's output. All 36 hook outputs are pre-final-norm; layer index is 0-based from the first decoder block.
