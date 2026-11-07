# Brief — 2026-11-07 — help desk -> Claude Code

## Goal (one sentence)
Pass G0: load the MolmoAct2 ladder in bf16 with residual-stream hooks, verify lineage by weight diffs, and document the layer correspondence.

## Experiment card
docs/experiments/EXP-000.md

## Constraints
- PLAN MODE FIRST. After I accept the plan: write it to docs/plans/EXP-000-plan.md, commit, push, stop. Run nothing until I write "approved: execute".
- GPU: one A40 48GB on RunPod. Everything persistent under /workspace. HF_HOME=/workspace/hf_cache.
- Download only: the two Qwen3-4B candidates, Molmo2-ER, MolmoAct2-Pretrain, MolmoAct2. Check free disk first.
- Pin the environment with uv (commit pyproject.toml + uv.lock). Device/dtype/model ids in configs/exp000.yaml.
- G0 only: no probing, no twins, no LIBERO.

## Done when
- results/EXP-000/: run_meta.json, models/<name>/ (config, param count, module tree), norms.csv, weight_diff.csv, two plots (png).
- Layer map + parent identification in docs/DECISIONS.md.
- Small results committed and pushed; checkpoints and activations gitignored.
- Handoff in docs/handoffs/ with "What you should understand".

## Things to check carefully
- Before writing hook code, check whether Spectra (Neo et al., ACL 2026) supports Molmo2/MolmoAct2. Report; don't adopt without asking.
- Molmo2-ER may need github.com/allenai/molmo2. Try that before hacking around it.
- HF hidden_states: index 0 = embeddings; the last entry may include the final norm. Compare with your hooks.
- bf16 patches change model code: record exactly what was patched (diff in results/EXP-000/patches.md).
- Self-diff must be exactly 0. Weight diffs on decoder weights only; list any params present in one model but not the other.
- Plan must state the exact HF ids and revisions (commit hashes) you will pin.
