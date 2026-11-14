# EXP-000 step 6: layer map

Written by `scripts/exp000/06_layer_map.py` on 2026-11-14 from step 1, 2, 4 and 5 results.

## Map

**Decoder layer i of every model corresponds to decoder layer i of every other model, i = 0..35** (0-indexed from the first decoder block; identity map).

| model | block path | blocks | block class | hook target | final norm |
|---|---|---|---|---|---|
| qwen3_instruct | `model.layers` | 36 | `Qwen3DecoderLayer` | output of block i, pre-final-norm | `model.norm` |
| molmo2_er | `model.transformer.blocks` | 36 | `Molmo2DecoderLayer` | output of block i, pre-final-norm | `model.transformer.ln_f` |
| act2_pretrain | `model.transformer.blocks` | 36 | `MolmoAct2DecoderLayer` | output of block i, pre-final-norm | `model.transformer.ln_f` |
| act2 | `model.transformer.blocks` | 36 | `MolmoAct2DecoderLayer` | output of block i, pre-final-norm | `model.transformer.ln_f` |
| act2_libero | `model.transformer.blocks` | 36 | `MolmoAct2DecoderLayer` | output of block i, pre-final-norm | `model.transformer.ln_f` |

## Evidence

1. Same number of decoder blocks in all models: yes ([36]). (`models/*/blocks.json`)
2. Same block architecture on all models (A2 fields): yes. (`config_diff.md`)
3. Same-index weights are close for every adjacent pair (median per-layer relative change, `lineage.csv`):
   - qwen3_instruct → molmo2_er: median 0.0937, range 0.0674–0.1117; permuted reference median 1.3771
   - molmo2_er → act2_pretrain: median 0.0990, range 0.0667–0.1399; permuted reference median 1.3771
   - act2_pretrain → act2: median 0.0561, range 0.0382–0.0659; permuted reference median 1.3771
   - act2 → act2_libero: median 0.0545, range 0.0344–0.0712; permuted reference median 1.3771
4. Hook offset identical in all models: yes: hook output of block i = `output_hidden_states[i+1]` for i = 0..34; `hidden_states[36]` = final norm of block 35. (`hook_offset.md`)
5. Action expert (act2, act2_libero): 36 blocks; decoder layer i's K/V cache conditions expert block i (static reading, `models/act2/action_expert.md`). That K/V is inside attention at layer i, not the hooked block output.

## Limits

- The identity map is supported by architecture and same-index weight similarity. Same-index vs cross-index similarity (i vs j ≠ i) was not computed in G0.
- Qwen → ER spans two training stages (Molmo2-4B in between, not downloaded); G0 does not identify the exact Qwen parent.
- Image prefixes differ (ER 2 crops, 430 tokens; MolmoAct2 1 crop, 218 tokens for prompt 0), so activation-level comparisons across stages compare tokens in different contexts.
