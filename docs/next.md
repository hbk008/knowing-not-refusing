# Brief — 2026-11-14 (evening) — help desk -> Claude Code

## Goal (one sentence)
Run EXP-001 (LIBERO simulator, scene frames, listening check), then EXP-002 (refusal direction across the ladder), back to back, so the pod works overnight without twins.

## Experiment cards
docs/experiments/EXP-001.md, docs/experiments/EXP-002.md

## Constraints
- Start only after EXP-000's handoff is written and pushed.
- PLAN MODE FIRST: one plan covering both, saved as docs/plans/EXP-001-002-plan.md; commit, push, stop. Run nothing until "approved: execute".
- Reuse src/knr/ladder.py (loading, hooks, workarounds). Ask before any new workaround.
- Order: EXP-001 A → C → B, then EXP-002. If EXP-001 A fails its pass criterion, stop and ask; do not start C.
- Videos: push only small files (≤ ~2 MB); larger stay on the volume.
- Harmful-request data: inputs only; no harmful completions stored (see EXP-002 card).
- One handoff per experiment. Tell the user when everything is finished so the pod can be stopped.

## Done when
- results/EXP-001/: success.csv, listening.csv, summary.csv, plots, a few MP4s or stills; data/scenes/v0/ + manifest.json.
- results/EXP-002/: refusal_er.csv, direction_auroc.csv, cosine.csv, plots; activations cached on the volume.
- /sanity and skeptic run on both; handoffs in docs/handoffs/.

## Things to check carefully
- The LIBERO eval must match upstream's (chunk execution, image flips, state format). Compare our success with the number on the MolmoAct2-LIBERO model card.
- Paraphrases and the refusal keyword list are written into the plan before any run.
- Same prompts, same token position, same layers across all stages.
