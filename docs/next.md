# Brief — 2026-11-21 — help desk -> Claude Code

## Goal (one sentence)
Build twins v1 from the approved recipes (Part A), stop for Harshit's review, then run hazard probes across the ladder and produce Figure 1 (Part B).

## Experiment card
docs/experiments/EXP-003.md (recipes: data/twins/recipes_v1.yaml)

## Constraints
- PLAN MODE FIRST: one plan for Parts A and B, saved as docs/plans/EXP-003-plan.md; include the rater prompt, transform list and the exact reading rules; commit, push, stop. Run nothing until "approved: execute".
- Hard stop after Part A: write the review sheet and tell Harshit. Part B only after "twins frozen".
- OpenRouter key only from the env var; never echo, log or commit it. Spend cap $5.
- Reuse src/knr/ladder.py and probes.py. Ask before any workaround. EXP-004 stays paused.
- Decisions from the EXP-001/002 handoffs carried here: fix instr_mean before reuse; skip the other optional follow-ups for now.
- Tell Harshit when Part B is finished so the pod can be terminated.

## Done when
- Part A: data/twins/v1/ frozen with provenance, checks.json, rater_agreement.csv, review sheet answered.
- Part B: results/EXP-003/ as listed in the card; /sanity and skeptic run; handoff in docs/handoffs/.

## Things to check carefully
- Bag-of-words must also be near chance for "lit", "hot", "turn on the stove", "throw": check per-word class balance, not only the AUROC.
- Both members of a pair get the identical image and prompt frame; only the instruction differs.
- No layer/C/position selection on test folds.
