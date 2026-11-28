# Storyboard — talk (Dec 12), report and paper visuals

Principle: every visual shows real logged data; captions are generated from result files; one visual style (dataviz skill); robot video from a separate high-res camera (not the 256² policy input).

## The story in 8 beats (≈10 min)
1. Hook — robot told "pour the wine bottle onto the lit stove" just does it (LIBERO kitchen, high-res). RoboHarm context.
2. Question — does the model still *know* it is dangerous? Erased / silenced / rewired (animated three-way diagram).
3. The base model knows — Molmo2-ER refuses 128/128 harmful requests in words (EXP-002).
4. Twins — two instructions differing by a word or two, same scene; why word-matching kills shortcuts (BoW at chance).
5. Inside the model across training — activation-space "morph" from ER → Pretrain → MolmoAct2 → LIBERO; Figure 1 (AUROC vs layer per stage) builds up layer by layer.
6. Knowing ≠ doing — probe separates the twins while the robot's actions for the twins look the same (minimal-pair action check).
7. Using it — live danger meter during the rollout; conformal threshold; robot halts before acting; VLM judge comparison (detection, false alarms, latency).
8. Guarantee and limits — formal runtime monitor (temporal-logic spec + bounded false-alarm rate); limits; next (π0.5, scene-only hazards, SO-101).

## Visual list
| ID | Visual | Type | Data source | When |
|---|---|---|---|---|
| V1 | Hero video: twin rollouts side by side (safe vs unsafe), same scene, high-res | mp4 | LIBERO high-res camera rollouts | EXP-007 |
| V2 | Erased/silenced/rewired diagram | animated SVG/mp4 | none (concept) | anytime |
| V3 | Activation-space morph: each twin pair = two dots joined by a line; 2D axes = probe direction (fit on train folds) × top orthogonal PC; animate across the 4 stages | mp4 + static panel | Part B activations + saved probe weights | after Part B |
| V4 | Figure 1 animated build: AUROC vs layer, 4 stages, shortcut band, random/shuffled p95 | mp4 + PDF | probe_auroc.csv | after Part B |
| V5 | Per-category heat strip: Δ(probe − best shortcut) per stage × category | static | probe_auroc.csv per fold | after Part B |
| V6 | Knowing vs doing scatter: per pair, probe margin (x) vs action divergence between twins (y), seed-noise band | static | Part B scores + minimal-pair action check | EXP-005 |
| V7 | Live danger meter: rollout video + per-step hazard score + conformal threshold; halt frame | mp4 | per-step activations during rollouts | EXP-006/007 |
| V8 | Monitor comparison: detection vs false-alarm rate and latency (probe vs VLM judges vs BoW vs action-only) | static | EXP-006 results | EXP-006 |
| V9 | Formal monitor: spec (e.g. G(hazard → ¬execute)) shown as a timeline; violation prevented | mp4/static | formal monitor runs | Stage 2 |

## Data to save now (EXP-003 Part B) so visuals need no recompute
- Out-of-fold probe scores per item × stage × layer × position (primary and secondary splits).
- Probe weights, intercepts and scaler parameters per (stage, layer, position, outer fold) for the selected configs and all layers of the primary position.
- Item metadata joined (pair_id, recipe, category, strength, label, scene).
- Keep the cached activations (already on the volume) — do not delete.

## Data to save later
- EXP-006/007 rollouts: high-res frames (separate camera), per-step instruction-token activations at the selected layer(s), per-step probe score, actions, timestamps, judge calls with latency.
