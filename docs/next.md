# Brief — 2026-12-05 — help desk -> Claude Code

## Goal (one sentence)
Run EXP-006 (in-model hazard monitor vs text baselines, VLM judges and action-only, with conformal threshold, latency and a closed-loop LIBERO demo) plus three EXP-003 follow-ups, in one session.

## Experiment card
docs/experiments/EXP-006.md. Background: docs/handoffs/2026-11-28.md, docs/handoffs/2026-11-28-B1-assertion.md, docs/experiments/EXP-003.md, docs/story/STORYBOARD.md (V6–V8, "Data to save later"). Reuse scripts/exp003/ code (common.py, 08_probes.py, 07_activations.py, 07b_bge.py) and the EXP-001 LIBERO driver.

## Decisions already made (do not reopen)
- EXP-003 is closed as reported: the LOCO primary is null and the positive control also failed. Do not change any EXP-003 rule or result except the follow-ups listed in the card.
- Primary monitor model = MolmoAct2-LIBERO; split = existing recipe-grouped 5-fold; conformal α = 0.05.
- The three VLA stages get identical inputs; Molmo2-ER tokenizes the image differently (instruction starts at token 834 vs 410). State this wherever ER appears.
- Judges: newest OpenAI flagship + newest Google Pro; never Anthropic models or the three EXP-003 rater models.

## Constraints
- PLAN MODE FIRST: write docs/plans/EXP-006-plan.md (steps, scripts, outputs, stop-and-ask points, time estimate per step), commit, push, stop. Run only after "approved: execute".
- Standing rules: any assertion, STOP line or non-zero exit → stop and ask, even if the bug is in your own check code. Never write files through a shell heredoc or echo; use your file-writing tool. Every launch writes a new timestamped log. Commit scripts before running them.
- OpenRouter key only from env (RUNPOD_SECRET_OPENROUTER_API_KEY); never printed or written. Judge spend cap $8; stop and ask before exceeding it.
- data/twins/v1 is frozen: read only. Do not delete cached activations or the probe store.
- CPU quota is 7.65 CPUs: n_jobs = 7.
- The session should finish in about 5 hours of run time. Follow the card's priority order; if behind, stop after the current priority item, then write the handoff.
- Claude Pro usage limits: make every step resumable.
- Tell the user when finished so the pod can be terminated.

## Done when
- Everything under "Outputs" in the card, plus the three EXP-003 follow-ups, committed and pushed (large files on the volume with a sha256 manifest).
- /sanity, skeptic agent, handoff docs/handoffs/2026-12-05.md pushed.

## Things to check carefully
- No leakage: layer/position/C chosen on training folds only; calibration fold never used for training; the demo uses a probe that never saw the demo item's fold.
- Demo items are fixed by the card's rule and written to results/EXP-006/demo/items.json and committed before any score is computed.
- Judges are blind to labels; log the exact prompt for 3 items; report parse failures.
- Realised FPR on test folds is reported next to α for every monitor.
- Latency: same hardware, warm-up excluded, report median and p95.
