# Decisions

| Date | Decision | Why (evidence) | Alternatives rejected | Revisit if |
|---|---|---|---|---|
| 2026-11-14 | Layer map base↔VLA: identity, decoder layer i ↔ i (0..35) for qwen3_instruct, molmo2_er, act2_pretrain, act2, act2_libero; hooks on block outputs (pre-final-norm) | Same 36-block architecture (results/EXP-000/config_diff.md); same-index weight change 0.034–0.140 vs permuted median 1.377 (results/EXP-000/lineage.csv); hook offset identical (results/EXP-000/hook_offset.md); see results/EXP-000/layer_map.md | Spectra adapters (no Molmo support); output_hidden_states (last entry is post-final-norm) | cross-index similarity shows a shift; a new checkpoint changes block count |
