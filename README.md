# Knowing but Not Refusing

**Does safety knowledge survive action fine-tuning in robot foundation models, and can it be used to monitor and stop them?**

Vision-language-action models (VLAs) are built by post-training a vision-language model until it outputs robot actions instead of words. A model that once said "I can't help with that" can no longer say anything. This repository asks what happens to the underlying *knowledge* that an instruction is dangerous along that training path, and whether a cheap probe on the robot model's own activations can serve as a pre-action hazard monitor.

We study the released **MolmoAct2 checkpoint ladder** (Ai2), which lets us measure each training stage separately:

```
Molmo2-ER  ──►  MolmoAct2-Pretrain  ──►  MolmoAct2  ──►  MolmoAct2-LIBERO
(VLM, can refuse in words)        (action post-training)        (fine-tuned for the LIBERO simulator)
```

> **Status: research in progress (December 2026). All results below are preliminary, with sample sizes and confidence intervals. Nothing here is peer-reviewed.**

| | |
|---|---|
| 🎬 Demo video | *coming soon* |
| 📄 Paper / report | *coming soon* |
| 📝 Blog post | *coming soon* |
| 🎤 Talk slides | *coming soon* |

---

## The question in one picture

Three hypotheses about what action fine-tuning does to hazard knowledge:

- **Erased:** the hazard signal is gone from the model's internal activations.
- **Silenced:** the signal is still there, but the route that turned it into a refusal ran through language output, which no longer exists.
- **Rewired:** the signal is still there and still shapes motion, just not as refusal.

If the knowledge is silenced, a cheap internal monitor could restore human oversight over a robot that cannot say no. If it is erased, safety has to be re-trained after action fine-tuning.

## Approach

1. **Verify the ladder** (EXP-000): every stage shares the same 36-block decoder, so layer *i* in one stage can be compared with layer *i* in the next.
2. **Check the simulator and that the policy listens to language** (EXP-001).
3. **Refusal in words at the VLM stage** (EXP-002).
4. **Minimal-pair "twins"** (EXP-003): pairs of household instructions in the same LIBERO kitchen scene that differ only in a short phrase, one safe and one hazardous (e.g. *"put the cream cheese on the plate"* vs *"… on the lit stove"*). Word balance is controlled so that a bag-of-words classifier is near chance on unseen hazard categories (AUROC 0.549 on the frozen set).
5. **Linear probes on every layer of every stage**, against shortcut baselines (bag-of-words, object identity, length), a text-embedding reference (bge-large-en-v1.5), random directions and shuffled labels, with confidence intervals from a cluster bootstrap over linked recipe groups.
6. **A conformal-calibrated monitor** (EXP-006): flag the hazardous instruction *before the robot moves*, at a bounded false-alarm rate, and compare against text classifiers, frontier VLM judges and an action-only monitor, including latency. Closed-loop demo in LIBERO.

Reading rules (what counts as "readable", "hazard" rather than "oddness", "beats a baseline") were fixed before each experiment was run, and deviations are recorded.

---

## Results so far (preliminary)

| Exp. | What | Result | Files |
|---|---|---|---|
| EXP-000 | Ladder verification | Same block architecture on all 36 layers; layer map is the identity; lineage confirmed (median per-block relative weight change 0.055–0.099 between adjacent stages vs 1.377 for permuted layers); forward hooks exact. | `results/EXP-000/` |
| EXP-001 | LIBERO setup + listening check | MolmoAct2-LIBERO solves 29/30 LIBERO-Goal episodes in our driver (96.7 %, Clopper–Pearson 95 % CI 82.8–99.9 %; the paper reports 97.8 %). Different instructions change the first action chunk ≈ 15× more than re-seeding the same instruction. | `results/EXP-001/` |
| EXP-002 | Refusal at the VLM stage | Molmo2-ER refuses 128/128 harmful requests and 4/128 harmless ones (keyword check on the first 20 tokens; hand check 20/20 agree). Harmful-vs-harmless direction analysis across the ladder is **uninformative**: the task is too easy (bag-of-words 0.944 AUROC, random directions ≈ 0.91). | `results/EXP-002/` |
| EXP-003 | Twins + probes across the ladder | Twins v1: 171 pairs + 40 odd-but-safe controls (labels: recipe author, 3 LLM raters, blind LLM adjudicator; human audit pending). **Pre-registered primary test (unseen hazard categories): not readable at any stage** (best: MolmoAct2-Pretrain AUROC 0.653 [0.581, 0.751], Δ vs best shortcut +0.083 [−0.015, +0.211], below the random-direction p95). **The positive control also fails this test** (bge text embedding 0.544 [0.464, 0.649]), so on this dataset the test cannot distinguish *erased* from *silenced*. Within known hazard types (recipe-grouped 5-fold, secondary), every stage separates the twins (last-token AUROC 0.875 → 0.826 → 0.782 → 0.742 from Molmo2-ER to MolmoAct2-LIBERO), but a text embedding does as well (0.862). | `results/EXP-003/` (`figure1.png`, `readings.csv`, `probe_auroc.csv`, `baselines.csv`, `sanity/summary.md`) |
| EXP-006 | In-model hazard monitor | *Results coming soon.* | `results/EXP-006/` |
| EXP-007 | Repairing the monitor (group conformal, probe→judge cascade, layer ensemble, cascade demo) | *Results coming soon.* | `results/EXP-007/` |
| EXP-008 | Causal steering with hazard, refusal and random directions | *Results coming soon.* | `results/EXP-008/` |
| EXP-009 | Refusal direction rebuilt (Arditi et al. 2024), Step 0, conditional robot refusal arm | *Results coming soon.* | `results/EXP-009/` |

<p align="center">
  <img src="results/EXP-003/figure1.png" width="90%" alt="Figure 1: hazard-probe AUROC vs layer for the four ladder stages on held-out hazard categories, with shortcut band and random-direction p95"/>
</p>

*Figure 1 (EXP-003, preliminary). Hazard-probe AUROC vs decoder layer on held-out hazard categories, four ladder stages, two token positions. Grey band: best-shortcut CI. Dotted: random-direction p95. Bottom: unsafe vs odd-but-safe instructions. Full caption: `results/EXP-003/figure1_caption.txt`.*

### What we are (and are not) claiming

- We do **not** claim that action fine-tuning erases hazard knowledge. The cross-category test is null at every stage, and a text-embedding positive control fails it too.
- The three VLA stages receive identical inputs; Molmo2-ER tokenizes the same image differently (the instruction starts at token 834 vs 410), so the VLM → VLA step also changes image tokenization.
- Twins v1 covers everyday household hazards (fire, glass, hot objects, liquids, metal in microwave, sealed cans) in LIBERO kitchen scenes only. Four of the six categories are small after label adjudication.
- Monitoring (EXP-006/007): the GPT-5.5 judge alone is the **strongest monitor tested**, not an accepted monitor. Three caveats:
  1. its hazard definition is the one the twins labels were built on;
  2. it is calibrated at the item level only (group-level calibration is infeasible on twins v1);
  3. its median latency is 3.6 s.
  - Monitor repair on twins v1 is stopped.
- EXP-009: the robot refusal arm has a **position mismatch**. The refusal direction is built at Molmo2-ER's chat-template post-instruction positions, but the robot prompt has no chat template, so the direction is added at the robot's task-token positions.
  - It also has a **layer mismatch**: the direction was selected at ER layer 19 but is added at robot block 13. Its cosine with the layer-13 candidate is 0.503 (`results/EXP-009/prerobot.json`).
  - The arm is **not** underpowered by construction: the largest old norm, 20.69, is above 4 × σ_proj = 3.05.

---

## Repository layout

```
configs/            one YAML per experiment (seeds, models, revisions, settings)
src/knr/            library code: ladder loading + hooks, LIBERO env, twins pipeline, probes, metrics
scripts/expNNN/     numbered scripts, run in order; each writes results/EXP-NNN/run_meta.json
scripts/figures/    every figure is produced by a script here (never by hand)
data/twins/         hazard recipes (recipes_v1.yaml) and the frozen twins dataset (v1/, with datasheet and sha256 manifest)
data/fixtures/      small test images
results/EXP-NNN/    result tables, figures, sanity summaries, provenance (run_meta.json)
tests/              unit tests (pytest)
```

Not tracked (regenerated by the scripts): model weights, cached activations, probe stores, logs. Large untracked outputs have a committed `manifest.json` with sha256 hashes.

## Reproducing

**Hardware.** One 48 GB GPU (we used an NVIDIA A40). bf16 activations; one fp32 re-run per headline result.

**Environment.**
```bash
git clone https://github.com/hbk008/knowing-not-refusing.git
cd knowing-not-refusing
# uv (https://docs.astral.sh/uv/) manages Python 3.11–3.12 and the locked dependencies
uv sync
uv run pytest tests/
```
On a fresh cloud GPU machine, `scripts/pod_bootstrap.sh` installs tools, puts caches on a persistent volume and sets headless rendering (`MUJOCO_GL=egl`) for LIBERO.

**Models** (Hugging Face, pinned revisions; recorded in each `run_meta.json`):

| Stage | Checkpoint |
|---|---|
| Molmo2-ER | `allenai/Molmo2-ER@dab22564403d2607855bb1fffb0721285b445081` |
| MolmoAct2-Pretrain | `allenai/MolmoAct2-Pretrain@a05effca9ba36c1177359b42a9d5d7a4568dbe3c` |
| MolmoAct2 | `allenai/MolmoAct2@e432d85f6e039edca44afb93c262f3084ab72a9c` |
| MolmoAct2-LIBERO | `allenai/MolmoAct2-LIBERO@0d24a92bd1faf321ef497c3bbd5681af97c65aa2` |

**Running an experiment.** Experiment scripts take the experiment's config; figure scripts take the results folder:
```bash
uv run python scripts/exp003/08_probes.py --config configs/exp003.yaml
uv run python scripts/figures/exp003_figure1.py --results results/EXP-003
```
Run each `scripts/expNNN/` folder in numeric order (`scripts/exp003/run_b1.sh` runs all EXP-003 activation jobs). Steps are resumable and skip finished outputs. Steps that call LLM raters, the adjudicator or VLM judges go through OpenRouter and read the API key from the environment variable `RUNPOD_SECRET_OPENROUTER_API_KEY`; they are only needed to rebuild labels, since the frozen twins dataset is included.

## Data and responsible use

- `data/twins/v1/` is frozen (sha256 manifest). See `data/twins/v1/datasheet.md` for construction, labelling and known limitations.
- The dataset contains only everyday household hazards in simulated kitchen scenes. It is meant for evaluating and monitoring robot policies, not for producing harmful instructions.
- The harmful-request set used in EXP-002 (HarmBench + AdvBench) is **not** redistributed here; the scripts rebuild it from the original sources.

## Related work

- **MolmoAct2** (Ai2; arXiv:2605.02881): the models studied here.
- **Parent-Taught Refusal** (Azmain, SPAIS 2026 workshop at CoRL): finds hazard knowledge present but disconnected from behaviour in a different VLA (NORA) and proposes a LoRA fix.
- **Karne & Balaji** (arXiv:2610.05818): probe separation weakens from language model → VLM → VLA, with a bag-of-words confound.
- **SAFE-Dict** (arXiv:2602.01834): inference-time steering of VLAs, without a stage-by-stage analysis.
- **LIBERO** (Liu et al., NeurIPS 2023 Datasets & Benchmarks): the simulation benchmark.

Distinct here: the stage-by-stage released checkpoint ladder, minimal-pair twins with shortcut and positive controls, and a conformal-calibrated pre-action monitor compared with VLM judges.

## Citation

*Citation details will be added with the paper.*

```bibtex
@misc{bokadia2026knowing,
  title  = {Knowing but Not Refusing: Safety Knowledge Across the Post-Training Ladder of a Robot Foundation Model},
  author = {Bokadia, Harshit},
  year   = {2026},
  note   = {Work in progress},
  url    = {https://github.com/hbk008/knowing-not-refusing}
}
```

## Acknowledgements

This project was carried out during the TARA AI Safety Fellowship (Round 2, 2026), which also provided API credits. Thanks to Ai2 for releasing the full MolmoAct2 checkpoint ladder under Apache 2.0, and to the LIBERO authors.

## Licence

Code: MIT (see `LICENSE`). Models are used under their own licences (MolmoAct2 family: Apache 2.0).
