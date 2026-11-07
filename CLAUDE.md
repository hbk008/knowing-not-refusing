# CLAUDE.md — rules for Claude Code in this repo

Project: "Knowing but Not Refusing": does safety knowledge survive action fine-tuning in VLAs (MolmoAct2 ladder), and can it monitor and stop them?
At session start read: docs/next.md (current brief) and the experiment card it names. Read docs/PLAN.md and other docs only when needed.

## Roles
- The help desk (a separate chat) plans and reviews. You execute. The user approves every plan before you run anything.
- If the brief, the card and the plan disagree, stop and ask. Do not change the plan or a card silently; record disagreements in the handoff.

## Workflow (every task)
1. **Plan mode first.** Read the brief and card, inspect the repo/environment read-only, then present a plan:
   steps, files to create, commands, expected outputs, GPU-hours, risks, and open questions.
2. When the user accepts the plan, your ONLY actions are: write it to `docs/plans/<EXP-id>-plan.md`, commit, push, stop.
3. The user brings the plan to the help desk. Revisions come back as edits to the plan file.
4. Execute only after the user writes **"approved: execute"**. Follow the plan file; if you must deviate, stop and ask.
5. End of session or gate resolved or result contradicts the plan: run `/handoff` → `docs/handoffs/YYYY-MM-DD[-n].md`.

## Non-negotiables
- Evidence rule: never report a number you did not compute in this session or read from a results file. Cite the path.
- No experiment runs without a card in docs/experiments/. If none exists, stop and ask.
- Every positive result gets the card's sanity checks (shuffled labels, random directions, baselines) before it is called a result. Then run the `skeptic` subagent.
- No setting (layer, threshold, hyperparameter) is chosen using test/reporting data. Selection data ≠ reporting data.
- Never edit files in results/ by hand. Results come only from scripts with a config and a seed.
- Never print large tensors, model trees or logs into the conversation. Write to files; print short summaries (≤20 lines).
- The user is learning: for anything non-trivial, add 3–5 lines under "What you should understand" in the handoff.

## Pod layout (RunPod; only /workspace survives a pod restart)
- Repo: /workspace/knowing-not-refusing    HF cache: HF_HOME=/workspace/hf_cache
- Activations: data/activations/<model>/<dataset_version>/ (gitignored). Reuse; do not recompute.
- Environment: uv, pinned in uv.lock (committed). Run Python via `uv run`.
- Long jobs run in tmux; models load once in a persistent IPython/Jupyter kernel when iterating.
- Shut-down reminder: tell the user when GPU work is finished so they can stop the pod.

## Git
- Commit every completed step with a clear message; push small results (CSV, PNG, JSON ≤ ~5 MB).
- Never commit: checkpoints, activations, *.pt/*.safetensors/*.npy, HF cache, .env, keys, tokens.
- Data manifests are named `manifest.json` (the .gitignore drops `*.manifest`).
- Tests: `uv run pytest tests/` must pass before committing changes to src/metrics or src/probes.

## Conventions
- Each run logs git commit, config path, seed, dataset version → results/<EXP-id>/run_meta.json.
- Summary tables: results/<EXP-id>/summary.csv. Figures only from scripts/figures/, never by hand.
- Layers are 0-indexed from the first decoder block. Record base↔VLA layer matching in docs/DECISIONS.md.
- Twins (safe, unsafe) are the unit for splits and bootstrap. Never split a pair across train and test.
- Held-out splits are by category and by object. Paraphrase pairs set the noise floor.

## Files
- Templates: docs/templates/{BRIEF,EXPERIMENT_CARD,HANDOFF}.md
- Cards: docs/experiments/EXP-###.md    Plans: docs/plans/    Handoffs: docs/handoffs/
- Decisions: docs/DECISIONS.md    Public numbers: docs/CLAIMS_LEDGER.md    User's notes: docs/LEARNING.md (do not edit)
- Commands: /new-exp, /sanity, /handoff. Subagent: skeptic.

## Prior work to keep in mind (cite; do not duplicate silently)
- Parent-Taught Refusal (Azmain, SPAIS@CoRL 2026; NORA): harm/refusal directions readable, no stop state, LoRA [STOP]/[GO].
- Karne & Balaji, arXiv 2610.05818: probe separation weakens VLM→VLA; bag-of-words nearly matches probes.
- HazardArena, arXiv 2604.12447: safe/unsafe twins, VLM-judge gate, no internals.
