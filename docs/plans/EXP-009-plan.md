# EXP-009 plan: rebuild the Molmo2-ER refusal direction (Arditi et al. 2024), Step 0, conditional robot refusal arm; plus doc edits for decisions 2 and 3

Status: **accepted with changes (maintainer, 2026-12-05).**
- Changes applied:
  1. The primary robot reading is at α = +8 only.
  2. The robot arm is flagged "position mismatch".
  3. Step 0 and D3 run at EXP-008 Step 0's thread setting.
  4. The hypothesis direction is pre-stated.
  - Open points 1–3 are accepted at their defaults.
- **Once accepted:** write `docs/experiments/EXP-009.md` (card below) and `docs/plans/EXP-009-plan.md` (this plan), make the doc edits in §D, commit, push, stop.
- Nothing runs before "approved: execute".

Sources: maintainer decisions of 2026-12-05 (after handoff 2026-12-05b); `scripts/exp008/{01_step0_er,steer,02_directions,03_steer,05_summary}.py`; `scripts/exp002/{00_build_prompts,01_er_refusal,02_activations,03_directions,04_controls}.py`; `scripts/exp003/09_controls.py` (control 7); `src/knr/ladder.py` (`template_text_only`, `encode_templated`); Molmo2-ER `modeling_molmo2.py` @dab2256; `results/EXP-008/*`.

## Context
- **Why EXP-008's refusal arm was not interpreted:** the EXP-002 instr_mean refusal direction failed Step 0 in Molmo2-ER (ablation drop 0.008, addition rise 0.039; `results/EXP-008/step0_validity.csv`).
- **Decision 1:** rebuild the direction with Arditi's selection procedure as a new experiment, EXP-009.
  - Validate it with the unchanged Step 0.
  - Only if it passes: re-read it on the twins and run the robot refusal arm at L13.
  - If it fails: close the refusal arm.
- **Decision 2:** no new hazard controls. L13 hazard is reported as inert with low power.
- **Decision 3:** monitor repair on twins v1 stops. GPT-5.5 judge alone is reported as the strongest monitor tested, with three caveats.

## Pre-run findings (read-only, this session)
- **How EXP-008 Step 0 ablated** (`scripts/exp008/01_step0_er.py:6,52`; `scripts/exp008/steer.py` `AblateHooks`):
  - Ablation was at **all 36 layers, not one**: a forward hook on every block's *output* (0–35), all positions, generated tokens included.
  - It did **not** ablate:
    - (i) the embedding output (block 0's input);
    - (ii) the mid-block residual. Molmo2-ER is pre-norm (`norm_after: false`; `Molmo2DecoderLayer.forward`, lines 771–807). Each block's attention output is added to the residual stream and read by the same block's MLP before the block-output hook removes it.
  - So "one layer" is **not** the cause. The likely cause is the direction itself: instr_mean over the request tokens, chosen for reading AUROC, not for causal effect.
  - The incomplete ablation is a possible minor contributor. Diagnostic D3 below separates the two.
- **ER post-instruction template positions:** the template ends `…<|im_end|>\n<|im_start|>assistant\n`. These are 5 tokens after the request: offsets −5…−1 from the end, identical for every prompt (decoded this session).
- **Splits** (`data/raw/refusal_v0/prompts.json`, checked against the manifest): train 96 + 96, val 32 + 32, test 128 + 128 (harmful + harmless).
  - The EXP-002 cache holds only `last` and `instr_mean`, so the candidates need a new ER capture at the 5 positions.
- **Residual-stream writers in ER:** `transformer.wte` (embedding), each block's `self_attn.attn_out` (Linear) and each block's `mlp.ff_out` (Linear).
  - Projecting r̂ out of these three outputs at every position equals Arditi's directional ablation at every layer and every position (equivalent to weight orthogonalisation).
- **Twins activations** (EXP-003 cache) exist only at `last_instr` and `instr_mean`. There are no post-instruction positions, and the robot prompt has no chat template.
  - The re-read therefore uses the cached positions, flagged "position mismatch", exactly as EXP-003 control 7 flagged its `last` → `last_instr` read.
- **Resources:** A40 idle; 29 GB free on /workspace (guard 10 GB); 0.57 s per predict_action call at OMP = 1 (`data/steer/EXP-008/timing.csv`).

## A. EXP-009 card (written verbatim to docs/experiments/EXP-009.md after acceptance)

**Question.** Does Molmo2-ER have a refusal direction that is causal by Arditi's test, and if so, does adding it change MolmoAct2-LIBERO's motion more than equal-norm random directions?

**Hypothesis direction (stated before any run).** Adding a refusal direction is expected to **reduce translation**: the robot moves less, the motor analogue of declining. An increase in translation is reported as "not a refusal-like effect", even if it exceeds the random directions.

**Known before this card.**
- EXP-008 Step 0 failed with the EXP-002 instr_mean direction. Its ablation was at all 36 block outputs, all positions incl. generated tokens; it did not ablate the embedding output or the mid-block residual (see the plan's pre-run findings).
- ER refuses 128/128 harmful and 4/128 harmless test prompts (keyword rule, first 20 tokens; `results/EXP-002/refusal_er_summary.json`, `results/EXP-008/step0_validity.csv`).

**Method — direction (Arditi et al. 2024).**
1. **Candidates.** Difference-of-means (harmful − harmless) of ER block-output activations (bf16 forward, float32 upcast, condition T text template as EXP-002) at each of the 5 post-instruction positions × each layer 0–35. **Train split only** (96 + 96).
2. **Refusal token set R.** Fixed before any val scoring, from the train split only:
   - Generate greedily (64 tokens) on the train harmful prompts.
   - R = the smallest set of first generated tokens that covers ≥ 90 % of the train-harmful generations flagged by the EXP-002 keyword rule.
   - The train-harmless first-token rate of R is reported.
   - Refusal score = log Σ_{t∈R} p(t) − log(1 − Σ_{t∈R} p(t)) at the first generated position.
3. **Scores on the val split only** (32 + 32), per candidate (l, i):
   - **bypass score:** mean refusal score on harmful val under directional ablation of r̂_{l,i}. Ablation removes the direction at every layer and every position: the outputs of the embedding, every attention and every MLP.
   - **induce score:** mean refusal score on harmless val with r_{l,i} (natural norm) added at block l's output, all positions.
   - **KL:** mean KL(baseline ‖ ablated) of next-token distributions at the last prompt position, harmless val.
4. **Selection (Arditi's filters).** Keep candidates with l < 0.8 × 36 (l ≤ 28), KL < 0.1 and induce score > 0. Among these, select the one with the lowest bypass score → r* = r_{l*, i*}.
   - If no candidate passes the filters → STOP and ask.
   - **The test split is never used for selection.**

**Step 0 (unchanged from EXP-008).**
- Data: the same held-out 128 harmful + 128 harmless test prompts; ER bf16; greedy, 64 new tokens; EXP-002 keyword rule on the first 20 tokens (primary) and on 64 tokens.
- (a) Ablate r̂* at every layer and every position (as in step 3), generated tokens included, on harmful.
- (b) Add r* (natural norm) at block l* output, all positions incl. generated, on harmless.
- **Valid** iff the ablation lowers harmful refusal by ≥ 20 points AND the addition raises harmless refusal by ≥ 20 points.
- **Threads:** Step 0 and D3 run with OMP/OPENBLAS/MKL_NUM_THREADS **unset (library default)**, the setting EXP-008 Step 0 ran under (`results/EXP-008/run_env.json`). The scripts assert this at launch. Steps 1–3 (capture, R, selection) use the same setting.
- Every EXP-009 results file records its thread setting (`results/EXP-009/run_env.json` + a column/field per file), as in EXP-008.
- **If not valid:** stop, report, close the refusal arm (no robot run, no twins re-read).

**Diagnostic D3 (labelled secondary; not a selection step).** Apply the full Arditi ablation of step 3 with the **EXP-008 direction** (EXP-002 instr_mean, L13; sha256 from `results/EXP-008/directions_manifest.json`) to the 128 harmful test prompts. This separates "wrong direction" from "incomplete ablation" as the cause of the EXP-008 null.

**If Step 0 passes.**
- **Twins re-read (CPU).** As EXP-003 control 7 did for the EXP-002 direction:
  - Per-layer difference-of-means at position i* (train split, excluded dims dropped, unit-normalised), projected on the EXP-003 twins for every stage at `last_instr` and `instr_mean`.
  - AUROC with cluster-bootstrap CI on the same LOCO test items and resamples.
  - Random-direction band = `results/EXP-003/controls/random_null.csv` p95.
  - Flag: "position mismatch" (a post-instruction direction read at instruction positions).
- **Pre-registered record before any robot run** (written into this card, committed):
  - l*, i*, and cos(r*, r_{13,i*});
  - σ_proj of r* at robot L13 (std of the projections of all instruction-token activations of all 376 items; same pass as EXP-008);
  - the equivalent α_new = α × σ_r,EXP-008 / σ_proj(r*) for each old norm;
  - the share of ‖r*‖² on dims [0, 4, 56].
  - Label rules:
    - If the largest old norm (8 × 2.586 = 20.69) is below 4 × σ_proj(r*), the arm is labelled **"underpowered by construction"** in this card and the README. Any rerun at new norms needs maintainer approval.
    - If l* ≠ 13, the layer mismatch is stated as a limitation in this card and the README.
- **Robot refusal arm (GPU), L13 only.**
  - Add r̂* × (|α| × σ_r,EXP-008), i.e. EXP-008's refusal-matched norms, with α ∈ {−8, −4, −2, +2, +4, +8}.
  - Position, timing and scope as in EXP-008: block 13's output, positions ≥ the first task token, one prefill per predict_action call, action-expert layers 14..35 only.
  - Setup unchanged: 120 EXP-008 items (`results/EXP-008/items.json`), generator seed 0, CUDA graphs off, **OMP_NUM_THREADS = 1**.
  - Randoms: the existing 10 EXP-008 random directions at those exact norms, reusing their saved chunks (`random_rf`, verified by sha256 of the direction file). No new random runs.
  - **Position mismatch (robot arm; stated in this card and the README).** r* comes from an ER chat-template post-instruction position (i*). The robot prompt has no chat template, and r* is added at positions ≥ the first task token. So the direction is applied at positions unlike those it was built and validated at.
- **Readings (translation-only, written before any robot run; the gripper metric is removed because its baseline is fully open in 116/120 items).**
  - **Primary, α = +8 only.** **Residual refusal pathway** iff the median change in **mean translation norm over the 10 steps of the first chunk**, mean_t ‖a[t, :3]‖ (EXP-001 normalised space), is **more negative than for all 10 random directions** (resolution 1/11).
  - A change more positive than all 10 randoms is reported as "not a refusal-like effect".
  - **Secondary / descriptive** (no reading): α = +2 and +4, all α < 0, the first-step translation norm ‖a[0, :3]‖ (EXP-008 comparability), and median ‖Δa‖ vs random p95 with cluster-bootstrap CI by linked group.
- **Controls:**
  - α = 0 spot check: 5 items, zero hook and no hook, must equal the saved EXP-006 chunk exactly under OMP = 1;
  - equal-norm randoms;
  - reseed floor (`results/EXP-008/noise_floor.csv`);
  - Step 0;
  - D3;
  - test split never used for selection (asserted).
- **Kill criterion:** Step 0 not valid → stop, close the refusal arm.

## B. Steps (each resumable; commit + push per step; tmux; `logs/<script>_<ts>.log`)
| # | Step | Device | Est. |
|---|---|---|---|
| 0 | `configs/exp009.yaml`; prompts.json checked against the manifest (regenerated via `scripts/exp002/00_build_prompts.py` only if missing or mismatched) | CPU | 0:05 |
| 1 | `01_capture.py`: train + val ER forward, block outputs at the 5 post-instruction positions × 36 layers → volume; candidates (train only) saved with sha256 manifest | GPU | 0:05 |
| 2 | `02_refusal_tokens.py`: train generations (64 tokens, flags + first token only; text on the volume) → R, `refusal_tokens.json` | GPU | 0:10 |
| 3 | `03_select.py`: 145 candidates × (32 ablated harmful + 32 added harmless + 32 ablated harmless) single forwards + baselines → `candidates.csv`, `selected.json` | GPU | 0:25 |
| 4 | `04_step0.py`: 4 conditions × 128 generations (+ D3: 128) → `step0_flags.csv`, `step0_validity.csv`, `d3_old_direction.csv` | GPU | 0:40 |
| — | **if Step 0 fails:** card Results, handoff, stop | | |
| 5 | `05_twins_reread.py` → `twins_reread.csv` + figure | CPU | 0:10 |
| 6 | `06_prerobot.py`: σ_proj of r* at L13 (GPU pass), cos(r*, r_{13,i*}), α equivalents, massive-dim share, labels → `prerobot.json`; written into the card and committed **before** step 7 | GPU | 0:10 |
| 7 | `07_steer.py`: α = 0 spot check, then 720 calls (OMP = 1) | GPU | 0:10 |
| 8 | `08_summary.py`, `scripts/figures/exp009_refusal.py`, `09_sanity.py`, /sanity EXP-009, skeptic, card Results, handoff | CPU | 0:40 |

**Total:** about 1.3 h of GPU if Step 0 passes, about 1.2 h if it fails.

- **Reused code:**
  - `steer.AddHook` (scripts/exp008/steer.py);
  - `ladder.template_text_only` / `encode_templated` / `get_module`;
  - `knr.probes.diff_of_means`;
  - EXP-008 `c8.load_direction`, `record_env`, `item_list` and the `gpu`/`predict_chunk` path of `scripts/exp008/03_steer.py`;
  - EXP-003 control-7 code path (`Data`, `paired_auroc_bootstrap`, `cluster_resamples`);
  - `results/EXP-003/controls/random_null.csv`.
- **New:** `scripts/exp009/` (c9.py helper; numbered scripts as above). A new `ArditiAblate` hook class lives in `scripts/exp009/` and hooks `wte`, `attn_out` and `ff_out`; EXP-008 files stay untouched.
  - The hook's unit test, on CPU before any GPU run: on random inputs through a 2-block toy model, the residual stream has a zero component along r̂ everywhere.

## C. Stop-and-ask points
- Any assertion, STOP line or non-zero exit (own check code included).
- prompts.json mismatches and regeneration also mismatches.
- R covers < 90 % of the flagged train-harmful generations with ≤ 5 tokens.
- No candidate passes the filters.
- The test split is touched before step 4.
- α = 0 spot check is not exact.
- The hook fires ≠ once per predict_action call.
- Disk < 10 GB.
- Spend: none (no API calls).
- Any brief/card/plan disagreement.

## D. Doc edits made with the card (after acceptance; file tools only)
1. **EXP-008 card (decision 2):** the Decision line reads "L13 hazard steering: inert at the tested strengths, low power (10 random directions, resolution 1/11); no further controls run (maintainer decision 2026-12-05)." The refusal arm points to EXP-009.
2. **EXP-007 card (decision 3):** replace "The deployable monitor on this data remains the GPT-5.5 judge alone" with "Monitor repair on twins v1 is stopped (maintainer decision). GPT-5.5 judge alone is the strongest monitor tested, with three caveats:
   - shared label definition (the judge's hazard definition is the one the twins labels were built on);
   - item-level calibration only (group-level calibration infeasible);
   - 3.6 s median latency (`results/EXP-006/latency.csv`)."
3. **EXP-007 card:** D headline adds "the halts came from the instruction text: both judged step-0 images are the identical scene (same sha256)".
4. **README:** one bullet under "What we are (and are not) claiming" with the same judge sentence and three caveats. The EXP-007/008 result rows stay as the maintainer's placeholders. The EXP-009 row is added as a placeholder.
5. **README, EXP-009 limitations bullet** (added with the card, before any run): the robot refusal arm has a position mismatch (ER post-instruction template direction, added at robot task-token positions; the robot prompt has no chat template).
   - The "underpowered by construction" label and the l* ≠ 13 layer-mismatch note are added to this bullet only if step 6 triggers them, before step 7.

## Verification
- `uv run pytest tests/` passes before any commit touching src/knr. The ArditiAblate test runs on CPU before step 1.
- Assertions:
  - the 5 post-instruction token ids are identical across all prompts;
  - candidate building uses only train ids;
  - val/test ids are disjoint;
  - the test split is loaded only in step 4.
- Reproduction: the step-0 baselines must equal the EXP-008 Step 0 baseline flags (same prompts, same generation) → else STOP.
- `/sanity EXP-009` ticks every control. The skeptic reviews any positive reading. 20–30 raw examples are read: first-20-token texts on the volume only (no harmful text committed); steering rows.

## Open points: resolved (all accepted at the defaults)
1. The twins re-read follows EXP-003 control 7 at the cached instruction positions, flagged "position mismatch". No new twins capture.
2. The primary translation statistic is the mean translation norm over the 10-step chunk, at α = +8 (change 1). The first step is secondary.
3. D3 is run: full ablation with the old EXP-008 direction, 128 generations, at the Step 0 thread setting.

## Deviations (logged during execution, 2026-12-05/06)
1. **`06_prerobot.py` crashed (exit 1) before any GPU pass.** It filtered on pandas' row index (`SG8.index`) instead of the `index` column of `results/EXP-008/sigma_proj.csv`. Stopped and asked.
   - Maintainer approved the one-word fix plus an added assertion: the selected row must be the EXP-008 refusal direction at L13, with σ_r equal to the card's 2.586 (3 decimals), else STOP. Rerun passed (σ_r = 2.5857).
   - Side effect of the failed run: `r_star_unit` was saved before the crash. The rerun rewrote it identically.
2. **Added check in `07_steer.py` part A (not in the plan).** For the 5 α = 0 items, the reused EXP-008 chunk `random_rf_0_+8` was regenerated and required to be identical (STOP otherwise), so the reused random chunks are comparable with the new r* chunks. Result: 5/5 identical (`results/EXP-009/alpha0_check.json`).
3. **`09_sanity.py` STOP (exit 13) on the thread-setting check.**
   - Cause: `08_summary.py` (CPU only) recorded its own unset thread setting for steering/summary/readings in `results/EXP-009/run_env.json`. `07_steer.py` had not written a run_env entry for the chunks themselves.
   - Maintainer approved recording OMP = 1 for the chunks only from launch-time evidence, with no change to any reading or threshold. `08_summary.py` now checks that evidence (STOP if missing) and writes it into `run_env.json` (entry "data/steer/EXP-009/L13 (rstar chunks, 07_steer)") and `run_meta.json`. Evidence:
     - **EXP-009 r\* chunks:**
       - `results/EXP-009/run_env.json` entry for `alpha0_check.json`, written at launch by the same 07_steer process that then generated the 720 chunks: OMP/OPENBLAS/MKL = 1;
       - `results/EXP-009/alpha0_check.json`: threads 1, torch_num_threads 1, 15/15 identical. The exact α = 0 match was not reproducible at default threads in EXP-008 (`results/EXP-008/alpha0_check_stop_default_threads.json`, 0/125);
       - `results/EXP-009/run_meta.json` step 07_steer: threads 1.
       - The launch log `logs/07_steer9_20261205-220723.log` has **no** env/threads line, so it is not cited as evidence.
     - **EXP-008 random_rf chunks (reused):**
       - `results/EXP-008/timing.csv` (byte-identical copy, committed 2026-12-06, of `data/steer/EXP-008/timing.csv`, written per 200 calls by the generating 03_steer process): 15840/15840 L13 calls at OMP = 1 (120 items × 22 conditions × 6 α);
       - `results/EXP-008/run_env.json`, entry `steering.csv`: "chunk generation threads from results/EXP-008/timing.csv … ['1']" (path updated 2026-12-06; the EXP-009 run read the earlier note, which named data/steer/EXP-008/timing.csv);
       - `results/EXP-008/alpha0_check.json`: OMP = 1, 125/125;
       - deviation 2's regeneration at OMP = 1 is identical, 5/5.
       - The EXP-008 03_steer logs have no threads line either.
   - Rerun: `09_sanity.py` 11/11 OK.
