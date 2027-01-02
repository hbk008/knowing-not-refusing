# Brief — 2027-01-02 — help desk -> Claude Code

## Goal (one sentence)
Start the multi-week evaluation study: run EXP-010 (CPU re-analysis of twins v1) and bring up four new LIBERO policies under EXP-012, as background jobs that keep running while this session is idle or rate-limited.

## Experiment cards
docs/experiments/EXP-010.md, docs/experiments/EXP-012.md (both committed before any run).

## Constraints
- Plan mode first: one plan file per card (docs/plans/EXP-010-plan.md, docs/plans/EXP-012-plan.md), commit, push, stop. Execute only after "approved: execute".
- Long jobs run as scripts in tmux windows with logs under logs/, never inside the chat loop, so GPU work continues if this session pauses. Each script is resumable (skips finished items).
- One GPU job at a time on the A40; CPU jobs (EXP-010) may run alongside.
- Check network-volume free space before downloading checkpoints; report the need before growing it.
- Do not modify data/twins/v1 or any results/EXP-00x folder. New outputs go to results/EXP-010/ and results/EXP-012/.
- Standing rules: any assertion, STOP or non-zero exit means stop and ask; never write files via shell heredoc or echo; commit scripts before running them.
- Write a short status note to docs/handoffs/<date>.md at least once per day (what ran, what passed, what is queued, GPU hours used).

## Done when
- EXP-010: results/EXP-010/ with per-split monitor table, realised-vs-nominal FPR curves, joint-miss table, rank table, design effects, shuffled-label check, run_meta.json.
- EXP-012: results/EXP-012/gates.csv (four policies x G-a to G-d), activations + manifests for passing policies on twins v1, action chunks, latency.csv, run_meta.json.

## Things to check carefully
- Read positions differ by tokenizer and prompt format: assert them per item (the Nov B1 incident came from a tokenizer mismatch).
- Flow/diffusion policies are stochastic: fix and record the noise seed.
- Thread count changes predicted actions: record it in every results file.
- The expert-only pi0.5 checkpoint covers LIBERO-Goal only.
