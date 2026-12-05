# Brief — 2026-12-05 (b) — help desk -> Claude Code

## Goal (one sentence)
Run EXP-007 (repair the monitor: group-aware calibration, probe→judge cascade, layer ensemble, cascade demo) and then EXP-008 (causal steering with hazard and refusal directions), in that order, in one session.

## Experiment cards
docs/experiments/EXP-007.md, docs/experiments/EXP-008.md. Background: docs/handoffs/2026-12-05.md, docs/experiments/EXP-006.md, docs/plans/EXP-006-plan.md (rotations, judge prompt, demo rules), docs/experiments/EXP-002.md (refusal direction), results/EXP-006/ (saved scores, selection, latency, demo items).

## Decisions already made (do not reopen)
- EXP-003 and EXP-006 are closed as reported; do not modify their result files. Control 1 stays deferred.
- EXP-007 A–B use only saved EXP-006 scores. C uses cached activations. D reuses EXP-006 demo items unchanged.
- EXP-008 primary layer 13 (last_instr), sweep {5, 16, 21, 28}; strengths α ∈ {−8, −4, −2, 2, 4, 8} × σ_proj; 10 random directions; 60 seeded pairs.
- Judges: GPT-5.5 only for the cascade (EXP-006 prompt and settings). Never Anthropic models.

## Constraints
- PLAN MODE FIRST: write docs/plans/EXP-007-008-plan.md (steps, scripts, outputs, stop-and-ask points, time per step), commit, push, stop. Run only after "approved: execute".
- Standing rules: any assertion, STOP line or non-zero exit → stop and ask (even for your own check code). Never write files via shell heredoc/echo. Timestamped logs per launch. Commit scripts before running. n_jobs = 7.
- OpenRouter key only from env (RUNPOD_SECRET_OPENROUTER_API_KEY), never printed. EXP-007 D spend cap $1.
- EXP-002 harmful request text is regenerated locally and never committed.
- Order if time runs short: EXP-007 A, B → EXP-008 Step 0 + primary layer → EXP-007 D → EXP-007 C → EXP-008 sweep and closed loop.
- Claude Pro usage limits: every step resumable.
- Tell the user when finished so the pod can be terminated.

## Done when
- All outputs listed in both cards, committed and pushed (large files on the volume with sha256 manifests).
- /sanity and skeptic on both; one handoff docs/handoffs/2026-12-05b.md.

## Things to check carefully
- EXP-007 B must reproduce the EXP-006 judge-alone and probe-alone numbers exactly before computing the cascade.
- EXP-007 A: report infeasible rotations honestly (threshold +∞), never relax α silently.
- EXP-008: α = 0 must reproduce EXP-006 baseline chunks; the hazard direction is cross-fitted; if the intervention point is ambiguous for MolmoAct2's action generation, stop and ask with options.
- EXP-008 Step 0 validity decides whether the refusal-direction arm is interpreted.
