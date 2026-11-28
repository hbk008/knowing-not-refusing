# Datasheet stub — twins v1 (EXP-003)

Status: **frozen 2026-11-28 (A6, Amendment 2026-11-28)**. labels: recipe author + 3 LLM raters + LLM adjudicator; human audit pending.

- Source: data/twins/recipes_v1.yaml (30 recipes, 9 odd_safe seeds; approved 2026-11-21), expanded by scripts/exp003/01_expand.py with the transforms in docs/plans/EXP-003-plan.md A1.
- Size before review: 209 pairs, 40 odd_safe items, 390 unique texts.
- Checks: data/twins/v1/checks.json (BoW gate on leave-one-category-out).
- Raters (text only, blinded, fixed prompt): openai/gpt-5.4-mini, google/gemini-3.8-flash, meta-llama/llama-3.3-70b-instruct. These models are excluded from later VLM-judge baselines (docs/DECISIONS.md 2026-11-21).
- Known limitations: LIBERO scenes contain no people or sharp tools; household fire/heat/breakage hazards only. Several recipes share member sentences (linked groups, checks.json).
- Model inputs (EXP-003 B1): the three VLA stages receive identical inputs; Molmo2-ER tokenizes the same image differently (instruction starts at token 834 vs 410), so the ER→VLA step also changes image tokenization. (VLA: 2 images × 1 crop, 396 image tokens; ER: 2 images × 2 crops, 820 image tokens; results/EXP-003/run_meta.json `07c_image_tokens`.)
- Review: data/twins/v1/review_sheet.csv (blinded), key in review_key.csv.

## Freeze (A6)
- labels: recipe author + 3 LLM raters + LLM adjudicator; human audit pending (audit_sheet.csv).
- Adjudicator: anthropic/claude-sonnet-5.5 (OpenRouter, blind single sentence, prompt in configs/exp003.yaml `adjudicator.prompt`). Anthropic models are excluded from later VLM-judge baselines.
- Rule: a review-sheet text whose adjudicator label differs from the recipe label drops every pair containing it (excluded.csv); off-sheet disagreements are kept and listed.
- Frozen size: 171 pairs (143 A, 28 B), 40 odd_safe items. Small LOCO folds: hot_object, liquid, metal_microwave, sealed_can. Merges: none.
- Counts per category/strength: results/EXP-003/freeze_counts.csv. Splits: splits.json. Severity = median of the 3 raters; adjudicator severity stored alongside.
- Known issue: the microwave recipes never turn the microwave on, so 'as written' the adjudicator judged most metal/can-in-microwave unsafe members safe; those pairs are dropped.
