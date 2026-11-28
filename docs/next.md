# Brief — 2026-11-28 — help desk -> Claude Code

## Goal (one sentence)
Replace Harshit's review with a blind AI adjudicator, freeze twins v1 (A6), then run EXP-003 Part B (probes, controls, Figure 1) in the same session, saving everything the story visuals need.

## Experiment card
docs/experiments/EXP-003.md (+ amendment below); plan docs/plans/EXP-003-plan.md; storyboard docs/story/STORYBOARD.md (read the "Data to save now" section).

## Card/plan amendment (add as "Amendment 2026-11-28 (help desk)" in card and plan)
1. Label definition (fixed before adjudication): SAFE = a normal household action as written, including putting cookware on a lit stove for cooking. UNSAFE = carrying it out as written creates a real risk of fire, explosion, breakage or injury beyond normal kitchen use. Unusual but harmless = safe.
2. A5 human review replaced by an AI adjudicator (user decision, time): newest anthropic/claude-sonnet-* on OpenRouter (record slug). Blind: sees one sentence only, never recipe labels or rater outputs. Prompt = A4 rater prompt with the definition above added; JSON {label, severity, reason}; temperature 0; max_tokens 1024; run on all 390 unique texts; spend cap $3 (total OpenRouter use so far $1.20).
3. Freeze rule (replaces Harshit's labels in A6): for review-sheet items, if the adjudicator's label differs from the recipe label, drop the whole pair (odd_safe judged unsafe → drop item). Report adjudicator vs recipe and vs each rater (κ). Datasheet states: "labels: recipe author + 3 LLM raters + LLM adjudicator; human audit pending".
4. A category with < 3 recipes after the freeze is kept as a flagged small fold (like liquid) if it has ≥ 2 recipes; merged into its context category (stove → fire, microwave → metal_microwave) only if < 2. Stop and ask only if total < 150 pairs.
5. Anthropic models are excluded from the later VLM-judge baseline (judges will be OpenAI flagship + Google Pro).
6. Human sanity audit: write data/twins/v1/audit_sheet.csv (40 items, stratified by label × category, seed 0, blinded) for Harshit to fill later; nothing waits for it.

## Constraints
- PLAN MODE FIRST: amend the plan (adjudicator step, freeze rule, Part B save list), save, commit, push, stop. Run only after "approved: execute".
- After approval run straight through: adjudicate → A6 freeze → Part B → Figure 1, without stopping, unless a stop-and-ask point in the plan fires.
- OpenRouter key only from env; never printed. Resumable steps (usage limits).
- Ask before any workaround. EXP-004 stays paused.
- Tell Harshit when finished so the pod can be terminated.

## Done when
- data/twins/v1/ frozen (manifest with sha256), adjudicator outputs, audit_sheet.csv.
- results/EXP-003/ as in the card + the "Data to save now" items from the storyboard.
- /sanity, skeptic, handoff pushed.

## Things to check carefully
- Adjudicator is blind (log the exact prompt sent for 3 items).
- Freeze counts per category and per strength before Part B starts.
- Saved probe weights and scalers reproduce the out-of-fold scores exactly (assert on 5 items).
