# CLAUDE.md — working rules for Claude Code in this repository

Project: "Knowing but Not Refusing": does safety knowledge survive action fine-tuning in vision-language-action models (MolmoAct2 checkpoint ladder), and can it be used to monitor and stop them?
At session start read docs/next.md (current task) and the experiment card it names. Read other docs only when needed.

## How work is organised
- Planning and review happen outside this agent. This agent executes approved plans.
- Every task starts in plan mode: inspect read-only, then propose steps, files, commands, expected outputs, compute estimate, risks and open questions.
- When the plan is accepted, the only actions are: write it to `docs/plans/<EXP-id>-plan.md`, commit, push, stop.
- Execution starts only after the maintainer writes **"approved: execute"**. Follow the plan file; if a deviation is needed, stop and ask.
- If the brief, the card and the plan disagree, stop and ask. Never change a plan or card silently.
- At the end of a session, when a gate resolves, or when a result contradicts the plan: run `/handoff`.

## Research standards
- Report only numbers computed in this session or read from a results file, and cite the path.
- No experiment runs without a card in docs/experiments/ (hypothesis, metric, baselines, kill criterion fixed in advance).
- Every positive result gets the card's controls (shuffled labels, random directions, lexical and object-only baselines) and a review by the `skeptic` agent before it is reported.
- No setting (layer, threshold, hyperparameter) is chosen on test data. Selection data and reporting data are disjoint.
- Twins (safe, unsafe) are the unit for splits and bootstrap resampling; a pair is never split across train and test. Held-out splits are by category and by object.
- Results come only from scripts with a config and a seed; never edit results/ by hand. Figures come only from scripts/figures/.
- Explain non-trivial implementation choices in the handoff ("What to understand").

## Environment (RunPod)
- Repo at /workspace/knowing-not-refusing on a persistent network volume; HF_HOME=/workspace/hf_cache.
- Python via uv; `uv.lock` is committed; run code with `uv run`. Long jobs run in tmux.
- Activations: data/activations/<model>/<dataset_version>/ (not tracked). Reuse; do not recompute.
- Each run writes results/<EXP-id>/run_meta.json (git commit, config path, seed, dataset version, model revisions).
- `uv run pytest tests/` must pass before committing changes to src/knr/metrics or src/knr/probes.
- Print short summaries (≤20 lines); write large outputs to files.

## Git
- Small commits with clear messages, one per completed step; push small results (CSV, PNG, JSON; under ~5 MB).
- Never commit checkpoints, activations, *.pt/*.safetensors/*.npy, caches, .env, keys or tokens.
- Data manifests are named `manifest.json`.

## Conventions
- Layers are 0-indexed from the first decoder block; base↔VLA layer matching is recorded in docs/DECISIONS.md.
- Templates: docs/templates/. Cards: docs/experiments/. Plans: docs/plans/. Handoffs: docs/handoffs/.
- Commands: /new-exp, /sanity, /handoff. Agent: skeptic.

## Related work to keep in view
- Parent-Taught Refusal (Azmain, SPAIS @ CoRL 2026; NORA).
- Karne & Balaji, arXiv:2610.05818 (implied harm; probes vs guards).
- HazardArena, arXiv:2604.12447 (safe/unsafe twins; VLM-judge gate).
