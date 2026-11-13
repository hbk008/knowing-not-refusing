# Brief — 2026-11-13 — help desk -> Claude Code

## Goal (one sentence)
Execute EXP-000 (G0 + first action chunk) per docs/plans/EXP-000-plan.md with the 2026-11-13 amendments in docs/experiments/EXP-000.md.

## Experiment card
docs/experiments/EXP-000.md (read the "Amendments" section first; it overrides the plan where they differ)

## Constraints
- Volume should now be 150 GB: check `df -h /workspace` first. If it is still ~94G, download everything except act2_libero and stop to ask.
- Pin act2_libero's revision before downloading and add it to configs/exp000.yaml with its HF-reported size.
- Order: env + tests → downloads (qwen3_instruct first, so Harshit can do the Module-1 exercise) → steps 1, 2, 5 → step 7 (action chunk) → GATE on docs/LEARNING.md → steps 3, 4, controls, plots → step 6.
- Commit and push after each step. Tell Harshit (in the session) the moment qwen3_instruct is on disk.
- Long jobs in tmux window 1 so window 0 stays free for the user.
- Stop and ask on: any kill criterion, remote-code patch needed, a second env needed, disk < 10 GB free.

## Done when
- Everything in the plan's §12, plus results/EXP-000/action_chunk.json (shape, dtype, wall time, determinism) and the act2–act2_libero weight-diff rows.
- Handoff in docs/handoffs/ with "What you should understand" (3–5 lines, plain words).

## Things to check carefully
- Self-diff exactly 0; swapped-order control clearly worse than the correct key map.
- Do not pick or tune anything on results. Report the bf16 vs fp32 numbers without thresholds.
- Shut-down reminder at the end.
