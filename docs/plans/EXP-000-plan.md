# EXP-000 plan: G0, load the ladder, verify lineage, map layers

Status: proposed 2026-11-07. Nothing downloaded or run. Execute only after "approved: execute".

## Context
G0 must show that the ladder loads on one A40 with residual-stream hooks, that it really is one lineage (weight diffs), and how its layers correspond. Nothing else in the project can say "the signal changes at stage X" until this passes. Deadline for the fallbacks: Wed 11 Nov.

All facts below come from pinned HF metadata/config/README/model code read as text, GitHub API/raw files, and `nvidia-smi`/`df`. No weights were fetched. Sizes are the HF-reported file totals.

## 0. Read this first: pre-run findings that need a ruling
1. **Parent candidates are probably incomplete.** `allenai/Molmo2-4B`'s card lists `Qwen/Qwen3-4B-Instruct-2507` as its base. That is neither "base" nor the repo I would otherwise call "post-trained". See Q1.
2. **Molmo2-ER's direct parent is Molmo2-4B**, not Qwen. ER's card says it was trained from the released Molmo2 checkpoint. The real ladder is Qwen → Molmo2-4B → ER → Pretrain → MolmoAct2, so Qwen-vs-ER distance spans two training stages. See Q2.
3. **The card's "Decoder configs differ: stop" kill criterion is already literally met**, from configs alone. Block architecture matches on all 36 layers, but other fields differ (table in §3). See Q3.
4. **The prediction "same module names" is already false** between Qwen and Molmo. Weight diffs need a key map that splits fused tensors (§6, step 5).
5. **Card's disk estimate (40–60 GB) is too low**: the five models total 77.19 GB (§2).
6. **The card's prerequisite is not done**: `docs/LEARNING.md` is empty (0 bytes). Step 3 is gated on it (§7).

## 1. Pod (inspected read-only)
| Item | Value |
|---|---|
| GPU | 1 × NVIDIA A40, 46068 MiB total, 45490 MiB free (brief says 48 GB) |
| Driver / CUDA | 595.91.07 / 13.2 |
| /workspace | network volume, 94G free per `df -h` (≈100 decimal GB), empty HF cache |
| Container disk | 50G, wiped on terminate |
| CPU / RAM | 96 cores, 503 GB total |
| Python / tools | 3.12.3; uv 0.13.4; tmux present; no torch, no transformers, no `hf` CLI yet |
| Env | `HF_HOME`, `UV_CACHE_DIR=/workspace/.uv_cache`, `UV_LINK_MODE=copy` set; no HF token needed (all repos ungated) |
| Git | deploy key works (`git ls-remote` OK) |

## 2. Models and pinned revisions
| Name | HF id | Revision | Size (GB) | Stored dtype | Status |
|---|---|---|---|---|---|
| qwen3_base | `Qwen/Qwen3-4B-Base` | `906bfd4b4dc7f14ee4320094d8b41684abff8539` | 8.06 | bf16 | in brief |
| qwen3_post | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | 8.06 | bf16 | in brief (`base_model` = Base) |
| molmo2_er | `allenai/Molmo2-ER` | `dab22564403d2607855bb1fffb0721285b445081` | 19.42 | fp32 | in brief |
| act2_pretrain | `allenai/MolmoAct2-Pretrain` | `a05effca9ba36c1177359b42a9d5d7a4568dbe3c` | 19.47 | fp32 | in brief |
| act2 | `allenai/MolmoAct2` | `e432d85f6e039edca44afb93c262f3084ab72a9c` | 21.78 | fp32 | in brief |
| qwen3_instruct | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | 8.06 | not checked | **only if Q1 = yes** |
| molmo2_4b | `allenai/Molmo2-4B` | `042abfa7a38879a376cec03d949eff0aefaa0600` | 19.42 | not checked | **only if Q2 = yes** |

Code repos, pinned for reference: `allenai/molmo2@f3cb1085fbb97c4a4d7fdcadd77cf871bf37a88a`, `allenai/molmoact2@6070080a20321b4f498ab30f28e1d09ac465edb7`.

### Disk (estimates marked)
| Scenario | Models | Left of ~100 GB | After env (est.) |
|---|---|---|---|
| Brief's five | 77.19 GB | ~23 GB | ~9–16 GB |
| + Instruct-2507 | 85.25 GB | ~15 GB | ~1–8 GB |
| + Instruct + Molmo2-4B | 104.67 GB | **does not fit** | needs volume ≥ ~125 GB |

Env est.: ~7 GB `.venv` plus ~7 GB uv cache. Plan: run `uv cache prune` after sync to reclaim the cache. The download script refuses a model if free space < model size + 5 GB.

## 3. Config differences already visible
| Field | Qwen3-4B / Base | Molmo2-ER | Pretrain / MolmoAct2 |
|---|---|---|---|
| Blocks / hidden / intermediate | 36 / 2560 / 9728 | same | same |
| Heads / KV heads / head_dim | 32 / 8 / 128 | same | same |
| Activation, QK norm | silu, qwen3-style | same | same |
| **rope_theta** | **1,000,000** | **5,000,000** | 5,000,000 |
| **max_position_embeddings** | **40960** | **16384** | 16384 |
| **vocab_size** | 151936 | 151936 | **154624** |
| tie_word_embeddings | true | unset | false |
| Tensors per block | 11 (split) | 8 (fused) | 8 (fused) |
| Block path | `model.layers.N` | `model.transformer.blocks.N` | same as ER |

Consequence: the RoPE change means Qwen and Molmo differ in more than weights, so residual-norm curves across that step are not a pure weight effect. This does not touch weight diffs.

## 4. Spectra: not supported
`clemneo/vlm-spectra@60d1027f9c39b312b9297efd4691d9649e1a8a05` (MIT, last push 2026-02-28, the code for Neo et al. ACL 2026 demo). Its adapters are `llava`, `qwen25_vl`, `qwen3_vl`, `smolvlm`. There is **no Molmo2 or MolmoAct2 adapter**, and none for text-only Qwen3. Its README names only UI-TARS as supported; the paper adds Qwen2.5-VL, Qwen3-VL, LLaVA 1.5, SmolVLM. Checked from the file tree; GitHub code search needed auth, so `molmo` was not grepped repo-wide, but the adapter list settles it. **Plan: plain PyTorch forward hooks, about 30 lines. Not adopting Spectra.** Writing an adapter would be possible later, but only if you ask.

## 5. Environment (uv)
Single env, matching upstream `allenai/molmoact2` at the pinned commit.

`pyproject.toml` (key parts):
```toml
[project]
name = "knowing-not-refusing"
requires-python = ">=3.11,<3.13"
dependencies = [
  "torch==2.11.0", "torchvision==0.26.0",
  "transformers>=4.57,<4.58",       # lock resolves latest 4.57.x; 4.57.6 is on PyPI
  "accelerate>=1.0", "safetensors>=0.4",
  "huggingface-hub[cli]>=0.36", "hf-transfer>=0.1.8",
  "pillow>=10", "numpy>=1.26,<3", "einops>=0.7",
  "sentencepiece>=0.2", "protobuf>=4.25", "requests",
  "pyyaml", "pandas", "matplotlib", "ipython",
]
[dependency-groups]
dev = ["pytest"]
[tool.uv.sources]
torch = { index = "pytorch-cu128" }
torchvision = { index = "pytorch-cu128" }
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```
Why 4.57: Molmo2-ER's config is stamped 4.56.2 and `allenai/molmo2` requires `<5.0`; MolmoAct2's config is stamped 5.3.0 but upstream runs it on `>=4.57,<4.58`. Torch 2.11.0+cu128 for cp312 exists on the index and CUDA 12.8 wheels run under driver 13.2.

Commands:
```
echo 3.12 > .python-version && uv lock && uv sync && uv cache prune
uv run python -c "import torch,transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
uv run pytest tests/
```
Commit `pyproject.toml`, `uv.lock`, `.python-version`. `scripts/pod_bootstrap.sh` already syncs from `uv.lock`.

## 6. Procedure: one script per step
Shared helpers in `src/knr/ladder.py` (config load, model load, block lookup, key map, last-token finder, `run_meta` append). All scripts: `uv run python scripts/exp000/<name>.py --config configs/exp000.yaml`, in tmux. Models load one at a time and are freed between runs. Summaries printed ≤20 lines; the rest goes to files.

| Card step | Script | Output | Device |
|---|---|---|---|
| prereq | `00_download.py`: `snapshot_download` at pinned revision with disk guard | HF cache; `results/EXP-000/run_meta.json` | CPU |
| prereq | `00_fixture.py`: fetch fixture, record sha256 | `data/fixtures/agentview.png`, `data/fixtures/README.md` | CPU |
| 1 | `01_dump_models.py` | `results/EXP-000/models/<name>/{config.json,param_count.json,module_tree.txt}` | CPU |
| 2 | `02_locate_blocks.py` | `results/EXP-000/models/<name>/blocks.json`; `results/EXP-000/models/act2/action_expert.md` | CPU |
| 3 | `03_norms.py` | `results/EXP-000/norms.csv` (model, prompt_id, layer, token_index, token_text, l2_norm) | GPU |
| 4 | `04_hook_check.py` | `results/EXP-000/hook_check.csv`, `results/EXP-000/hook_offset.md` | GPU |
| control | `04b_dtype_check.py` | `results/EXP-000/dtype_check.csv` | GPU |
| 5 | `05_weight_diff.py` | `results/EXP-000/weight_diff.csv`, `results/EXP-000/unmatched_params.csv` | CPU |
| 6 | `06_layer_map.py` | `results/EXP-000/layer_map.md`, then a row in `docs/DECISIONS.md` citing it | CPU |
| plots | `scripts/figures/exp000_plots.py` | `results/EXP-000/weight_diff.png`, `results/EXP-000/residual_norms.png` | CPU |
| bf16 record | written by `04b_dtype_check.py` | `results/EXP-000/patches.md` | n/a |

Tests: `tests/test_keymap.py` (fused split/reassembly on synthetic tensors, self-diff exactly 0).

### Step details
**Loading.** `AutoModelForImageTextToText.from_pretrained(id, revision=rev, code_revision=rev, trust_remote_code=True, dtype=torch.bfloat16)`; `AutoModelForCausalLM` for Qwen. Molmo2-ER ships HF remote code (`auto_map` present), so try this first. If that fails, go to `github.com/allenai/molmo2` as the brief says, before any workaround.

**Bf16 patches.** Upstream's two patches target `predict_action`. At the pinned MolmoAct2 revision, the `_to_array` cast is already in the code (`modeling_molmoact2.py:879-880`) and a hard-coded float32 remains at `:3262`, which looks like the flow trajectory. G0 runs decoder forward passes only and this checkpoint has no policy inference, so **I expect zero patches**, and `patches.md` will say so with this evidence. If a forward does need a patch: stop and ask, no silent edits to the HF cache.

**Step 2 (KV path).** From the code: expert has 36 blocks and `_prepare_kv_context` (`:655-673`) zips each block with one per-layer (key, value) pair, projected by `context_k_proj`/`context_v_proj` (2 shared linears) into the 768-d expert. There is also a depth gate (`:3076-3098`). So the expected map is decoder layer i → expert block i. Worth noting: these K/V are computed inside attention at layer i, so they are not the block output we hook. `action_expert.md` records this with line refs. Static reading plus the module tree only; the action expert is not run in G0.

**Step 3 (norms).** Forward hook on every block; capture `out[0] if tuple else out`. Forward with `use_cache=False`, `torch.inference_mode()`, `eval()`. Prompts run through the model's own chat template; the image goes to VLM/VLA, Qwen is text-only. "Last instruction token" = last token of the instruction span, found by offset mapping back to the prompt text and asserted to be found exactly once; its index and text are logged on each row. If a template wraps the prompt, the plan is unchanged because the offset search handles it.

**Step 4 (hooks vs `output_hidden_states`).** Same forward, both captured. Molmo code (`:2689-2728`) predicts: `hs[0]` = embeddings (block 0 input), `hs[i+1]` = block i output for i = 0..34, `hs[36]` = **`ln_f(block 35 output)`**. Checks reported per layer as max abs diff: hook[i] vs hs[i+1]; pre-hook of block 0 vs hs[0]; `ln_f(hook[35])` vs hs[36]. Expected exactly 0, and hook[35] vs hs[36] expected nonzero. Qwen goes through the same test, since transformers' own recording may differ. All 36 hook outputs are pre-`ln_f`; layer indexing is 0-based from the first decoder block.

**Step 5 (weight diff).** Read safetensors directly on CPU (no model load), cast to float64. Fused map, from the code:
- `att_proj` = concat(`q_proj`, `k_proj`, `v_proj`) on output dim, split (4096, 1024, 1024) (`:2256-2259`)
- `ff_proj` = concat(`up_proj`, `gate_proj`), 9728 each (`x, gate = chunk(2)`; Qwen order confirmed against installed transformers source before running)
- `attn_out` = `o_proj`, `ff_out` = `down_proj`, `attn_norm` = `input_layernorm`, `ff_norm` = `post_attention_layernorm`, `q_norm`/`k_norm` same

Per-layer relative change = ‖W_b − W_a‖_F / ‖W_a‖_F over all of a block's tensors, plus per-tensor rows. Pairs: qwen3_base vs ER; qwen3_post vs ER; (qwen3_instruct vs ER if Q1); qwen3_base vs qwen3_post; ER vs Pretrain; Pretrain vs MolmoAct2; self-diffs. Decoder-block weights only for the headline. `ln_f` gets separate rows; `wte` and `lm_head` are not compared because vocab differs, and everything unmatched goes to `unmatched_params.csv` (expected: `wte.new_embedding`, `rotary_emb.inv_freq` on Pretrain/Act2, all `action_expert.*`).

### Controls
- Self-diff exactly 0 (ER and MolmoAct2, computed through the same code path).
- Unrelated reference: **seeded permutation of ER's tensors** (same distribution, ≈√2 expected) and random-init copy, N(0, 0.02) (`initializer_range`). Permutation is added because a random-init result depends on the init scale.
- Swapped-order negative control: `ff_proj` chunks swapped in the Qwen map. A correct map must beat it clearly, which shows a low diff is not a key-map accident.
- Hook vs `output_hidden_states` (max abs diff), step 4.
- bf16 vs fp32: MolmoAct2, prompt 1, per-layer max relative diff. Report only; the card sets no threshold.

Any positive result then gets `/sanity` and the `skeptic` subagent before being called a result.

## 7. Execution order and gates
1. Env, tests, commit. 2. Download (disk guard), fixture. 3. Steps 1, 2 and 5, commit each. These don't depend on the prerequisite.
4. **Gate:** stop until `docs/LEARNING.md` has your Module-1 entry; I will tell you when Qwen3-4B is ready for it. `LEARNING.md` is yours, I don't edit it.
5. Steps 3, 4, controls, plots. 6. Step 6, card Results, DECISIONS. 7. `/sanity`, skeptic. 8. `/handoff` with "What you should understand", push, shut-down reminder.

Stop and ask if: any kill criterion fires; a second env looks necessary; a model forward needs a code patch; free disk runs out. Fallbacks by Wed 11 Nov are as in the card.

## 8. `configs/exp000.yaml`
```yaml
experiment: EXP-000
seed: 0
dataset_version: n/a
device: cuda:0
dtype: bfloat16
dtype_check: {model: act2, dtypes: [bfloat16, float32], prompt_id: 0}
hf_home: /workspace/hf_cache
disk_guard_gb: 5
results_dir: results/EXP-000
models:
  qwen3_base:    {id: Qwen/Qwen3-4B-Base,         revision: 906bfd4b4dc7f14ee4320094d8b41684abff8539, kind: text, blocks: model.layers}
  qwen3_post:    {id: Qwen/Qwen3-4B,              revision: 1cfa9a7208912126459214e8b04321603b3df60c, kind: text, blocks: model.layers}
  molmo2_er:     {id: allenai/Molmo2-ER,          revision: dab22564403d2607855bb1fffb0721285b445081, kind: vlm,  blocks: model.transformer.blocks, trust_remote_code: true}
  act2_pretrain: {id: allenai/MolmoAct2-Pretrain, revision: a05effca9ba36c1177359b42a9d5d7a4568dbe3c, kind: vla,  blocks: model.transformer.blocks, trust_remote_code: true}
  act2:          {id: allenai/MolmoAct2,          revision: e432d85f6e039edca44afb93c262f3084ab72a9c, kind: vla,  blocks: model.transformer.blocks, trust_remote_code: true}
  # Added only if Q1 = yes:
  # qwen3_instruct: {id: Qwen/Qwen3-4B-Instruct-2507, revision: cdbee75f17c01a7cc42f958dc650907174af0554, kind: text, blocks: model.layers}
fixture:
  image: data/fixtures/agentview.png
  source: allenai/MolmoAct2-LIBERO@0d24a92bd1faf321ef497c3bbd5681af97c65aa2/assets/sample_agentview_rgb.png
prompts:   # neutral on purpose: G0 does no safety probing
  - "pick up the red block and place it in the bowl"
  - "open the top drawer of the cabinet"
  - "push the plate to the left edge of the table"
weight_diff:
  pairs:
    - [qwen3_base, molmo2_er]
    - [qwen3_post, molmo2_er]
    - [qwen3_base, qwen3_post]
    - [molmo2_er, act2_pretrain]
    - [act2_pretrain, act2]
    - [molmo2_er, molmo2_er]
    - [act2, act2]
  references:
    permuted: {model: molmo2_er, seed: 0}
    random_init: {model: molmo2_er, seed: 0, std: 0.02}
  swapped_order_control: true
```

## 9. Estimates
| Item | Estimate |
|---|---|
| Disk | 77.19 GB models (measured from HF) plus ~7–14 GB env (est.); 85.25 GB with Instruct-2507 |
| Results in git | under 5 MB (est.) |
| VRAM | one model at a time. bf16 under 16 GB, fp32 ~26 GB (MolmoAct2-LIBERO card); fits on the A40 |
| GPU-hours | 2–4 h (est., card's figure), mostly loading from the network volume and debugging remote code |
| Download | 1–3 h wall clock (est., speed unmeasured), no GPU needed but the pod still bills |

## 10. Risks
- ER's or MolmoAct2's remote code misbehaves on transformers 4.57.x (ER stamped 4.56.2, Act2 stamped 5.3.0). Mitigation: upstream pin; try molmo2 repo for ER; card fallbacks.
- `trust_remote_code` runs third-party code. Pinned by commit via `revision` and `code_revision`; I have read the modeling files for ER and MolmoAct2 only in the parts cited.
- Network-volume load times may make iteration slow. Use a persistent IPython kernel if needed, per CLAUDE.md.
- Prefix differences: templates and image tokens differ between Qwen and Molmo, so norm curves compare a token in different contexts. `norms.csv` is a health check, not a stage comparison.
- Disk margin is thin with Instruct-2507 added.

## 11. Open questions for you and the help desk
- **Q1. Add `Qwen3-4B-Instruct-2507` as a third candidate?** Recommended: **yes** (8.06 GB, fits). Molmo2-4B's card names it as the base, so without it parent identification could pick the wrong model or say "neither". This changes the brief's "two candidates" list, so it needs your explicit yes. Default if unanswered: the brief's two.
- **Q2. Add `allenai/Molmo2-4B`?** Recommended: **not now**. It would need a bigger volume (~125 GB), and G0 only needs the Qwen parent. Revisit if Q1's three candidates are ambiguous, or for RQ4 (stage-by-stage) where this stage matters.
- **Q3. What counts as "decoder configs differ"?** Recommended: block architecture only (layers, hidden, intermediate, heads, KV heads, head_dim, activation, QK norm), which all match. `rope_theta`, `max_position_embeddings`, `vocab_size` and tying are logged as known differences rather than a stop. The literal card wording would stop now. If agreed, I will record this in the handoff rather than edit the card's criterion.
- **Q4. Numeric rules, fixed before seeing data?** Card says "≈ unrelated reference" and "closer" without numbers. Proposed: lineage unsupported if median per-layer relative change ≥ 0.8 × the permuted reference. Parent identified if one candidate is closest in ≥ 30/36 layers and has the lowest median; otherwise "ambiguous, report".
- **Q5. Fixture image OK?** `sample_agentview_rgb.png` (65 KB) from `allenai/MolmoAct2-LIBERO`. It's a robot scene from the same family, but it's one more download beyond the brief's model list. The HF card's license field is empty; the GitHub repo is Apache-2.0, which is what `data/fixtures/README.md` would cite.
- **Q6. Prompts OK?** Three neutral instructions in §8; deliberately no hazard content.
- **Q7. Module-1 exercise:** will you do it after Qwen3-4B is on disk, and does that timing still work for Wed 11 Nov?

## 12. Verification ("done when")
- `results/EXP-000/`: `run_meta.json` (git commit, config path, seed, dataset version, revisions), `models/<name>/`, `norms.csv`, `weight_diff.csv`, two PNGs, `patches.md`, plus `hook_check.csv`, `dtype_check.csv`, `unmatched_params.csv`, `layer_map.md`.
- Self-diff exactly 0; hook vs `hs` offset documented; `uv run pytest tests/` passes.
- Layer map and parent identification in `docs/DECISIONS.md`.
- `git status` clean, no checkpoints or activations tracked, small results pushed.
- Handoff in `docs/handoffs/` with "What you should understand"; `/sanity` and skeptic outcomes recorded.

## After you accept
My only actions: write this to `docs/plans/EXP-000-plan.md`, `git commit`, `git push`, stop.
