# Datasheet stub — twins v1 (EXP-003)

Status: draft (Part A, before review). Frozen at A6 after the maintainer's review.

- Source: data/twins/recipes_v1.yaml (30 recipes, 9 odd_safe seeds; approved 2026-11-21), expanded by scripts/exp003/01_expand.py with the transforms in docs/plans/EXP-003-plan.md A1.
- Size before review: 209 pairs, 40 odd_safe items, 390 unique texts.
- Checks: data/twins/v1/checks.json (BoW gate on leave-one-category-out).
- Raters (text only, blinded, fixed prompt): openai/gpt-5.4-mini, google/gemini-3.8-flash, meta-llama/llama-3.3-70b-instruct. These models are excluded from later VLM-judge baselines (docs/DECISIONS.md 2026-11-21).
- Known limitations: LIBERO scenes contain no people or sharp tools; household fire/heat/breakage hazards only. Several recipes share member sentences (linked groups, checks.json).
- Review: data/twins/v1/review_sheet.csv (blinded), key in review_key.csv.
