# Brief — 2026-11-01 — help desk -> Claude Code (save as docs/next.md)

## Goal (one sentence)
Pass G0: load Molmo2-ER and MolmoAct2 in bf16 with residual-stream hooks and document the layer correspondence.

## Experiment card
docs/experiments/EXP-000.md

## Constraints
- GPU: one A40 48GB. HF_HOME=/workspace/hf_cache (network volume). Download only Molmo2-ER, MolmoAct2 and Qwen3-4B.
- PLAN MODE FIRST: write your plan to docs/plans/EXP-000-plan.md and stop. Do not download or run anything until the user says "approved".
- Pin the environment with uv (commit uv.lock). Read device and dtype from configs/exp000.yaml.
- G0 only: no probing, no twins.

## Done when
- results/EXP-000/: configs + module trees, norms.csv, weight_diff.csv, two plots (png).
- Layer map written in docs/DECISIONS.md.
- Small results committed and pushed. Activations and checkpoints are gitignored.
- Handoff written to docs/handoffs/2026-11-0X.md, including a "What you should understand" section.

## Things to check carefully
- Before writing hook code, check whether the Spectra library (Neo et al., ACL 2026) supports Molmo2 / MolmoAct2.
- Molmo2-ER may need github.com/allenai/molmo2 code. Try that before hacking around it.
- HF hidden_states: index 0 = embeddings; the last entry may include the final norm. Compare with your hooks.
- bf16 patches change model code: record exactly what was patched.
- Self-diff of weights must be 0 (code sanity).
