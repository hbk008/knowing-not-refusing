# EXP-000 plan: G0, load the ladder, verify lineage, map layers, first action chunk

Status: proposed 2026-11-07; **amended 2026-11-14** to match the card's 2026-11-13 amendments and the brief (docs/next.md). Nothing downloaded or run. Execute only after "approved: execute".

## Changes in this revision (2026-11-14)
Only these. Everything else is as it was on 2026-11-07.
- Models: added `act2_libero` (pinned, HF size) and `qwen3_instruct` = `Qwen/Qwen3-4B-Instruct-2507`. Dropped `Qwen3-4B-Base`, `Qwen3-4B` and the optional `Molmo2-4B` (card A1).
- Weight-diff pairs now match the card's Method list (card A1, Method).
- Kill criterion "decoder configs differ" now means block architecture only (card A2).
- Numeric lineage rule fixed (card A3). Parent identification is dropped, because the card says G0 does not identify the exact Qwen parent.
- New step 7 (G0b): one action chunk from `act2_libero`, including a plain description of its inputs and outputs (card A5).
- Step order, disk checks, tmux and stop rules follow the brief.
- Consequential edits: §0, §1 (volume), §3 (Qwen column), §9, §11 and §12 updated to match. Fallback dates now follow the card (Sun 15 Nov, Fri 20 Nov) rather than Wed 11 Nov. The dtype check uses prompt 0, matching the card and §8 (the old §6 text said prompt 1, which contradicted §8).

## Context
G0 must show that the ladder loads on one A40 with residual-stream hooks, that it really is one lineage (weight diffs), and how its layers correspond. Since this revision it must also show that MolmoAct2-LIBERO produces an action chunk. Nothing else in the project can say "the signal changes at stage X" until this passes. Fallback deadlines, from the card: Sun 15 Nov (ER load, MolmoAct2 hooks) and Fri 20 Nov (action chunk).

All facts below come from pinned HF metadata/config/README/model code read as text, GitHub API/raw files, and `nvidia-smi`/`df`. No weights were fetched. Sizes are the HF-reported file totals.

## 0. Pre-run findings (status after the 2026-11-13 amendments)
1. ~~Parent candidates probably incomplete.~~ **Resolved (A1):** the only Qwen model is now `Qwen3-4B-Instruct-2507`, which `allenai/Molmo2-4B`'s card names as its base. G0 does not try to identify the exact parent.
2. **Molmo2-ER's direct parent is Molmo2-4B**, not Qwen. ER's card says it was trained from the released Molmo2 checkpoint. The real ladder is Qwen → Molmo2-4B → ER → Pretrain → MolmoAct2 → MolmoAct2-LIBERO, so the Qwen-vs-ER distance spans two training stages. Molmo2-4B is deferred to the paper phase (A1).
3. ~~"Decoder configs differ: stop" already met.~~ **Resolved (A2):** this now means block architecture only, and block architecture matches on all 36 layers for all five models (§3). Other differing fields are logged as known differences.
4. **The prediction "same module names" is already false** between Qwen and Molmo. Weight diffs need a key map that splits fused tensors (§6, step 5).
5. **Disk:** the five models total 90.51 GB (§2). The volume is now 140G per `df -h` (≈150 GB decimal), so this fits.
6. **The card's prerequisite is not done**: `docs/LEARNING.md` was empty at planning time. Steps 3–4 are gated on it (§7).

## 1. Pod (inspected read-only)
| Item | Value |
|---|---|
| GPU | 1 × NVIDIA A40, 46068 MiB total, 45490 MiB free (brief says 48 GB) |
| Driver / CUDA | 595.91.07 / 13.2 |
| /workspace | network volume, **140G size, 140G free per `df -h` on 2026-11-14** (≈150 GB decimal), empty HF cache |
| Container disk | 50G, wiped on terminate |
| CPU / RAM | 96 cores, 503 GB total |
| Python / tools | 3.12.3; uv 0.13.4; tmux present; no torch, no transformers, no `hf` CLI yet |
| Env | `HF_HOME`, `UV_CACHE_DIR=/workspace/.uv_cache`, `UV_LINK_MODE=copy` set; no HF token needed (all repos ungated) |
| Git | deploy key works (`git ls-remote` OK) |

## 2. Models and pinned revisions
| Name | HF id | Revision | Size (GB) | Stored dtype |
|---|---|---|---|---|
| qwen3_instruct | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | 8.06 | bf16 |
| molmo2_er | `allenai/Molmo2-ER` | `dab22564403d2607855bb1fffb0721285b445081` | 19.42 | fp32 |
| act2_pretrain | `allenai/MolmoAct2-Pretrain` | `a05effca9ba36c1177359b42a9d5d7a4568dbe3c` | 19.47 | fp32 |
| act2 | `allenai/MolmoAct2` | `e432d85f6e039edca44afb93c262f3084ab72a9c` | 21.78 | fp32 |
| act2_libero | `allenai/MolmoAct2-LIBERO` | `0d24a92bd1faf321ef497c3bbd5681af97c65aa2` | 21.78 (21,781,549,144 B) | fp32 |

`act2_libero`'s revision is HF `main` as of 2026-11-14 (last commit 2026-05-23, "Update paper link text"), the same revision the fixture was already pinned to. Its size is the HF-reported sibling total. `qwen3_instruct`'s pin is still HF `main` (last modified 2025-09-17).

Dropped (A1): `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-4B`, `allenai/Molmo2-4B`.

Code repos, pinned for reference: `allenai/molmo2@f3cb1085fbb97c4a4d7fdcadd77cf871bf37a88a`, `allenai/molmoact2@6070080a20321b4f498ab30f28e1d09ac465edb7`.

### Disk (estimates marked)
| Item | Size |
|---|---|
| Five models | 90.51 GB (HF-reported) |
| Env | ~7 GB `.venv` + ~7 GB uv cache (est.), cache pruned after sync |
| Fixtures | 2 × ~65 KB |
| Left of ≈150 GB | ~45–52 GB (est.) |

Disk checks (brief):
- Before any download, run `df -h /workspace`. If it still shows ~94G, download everything except `act2_libero` and stop to ask. (On 2026-11-14 it shows 140G.)
- The download script refuses a model if free space after the download would be under 10 GB (`disk_guard_gb: 10`). Any time free space drops under 10 GB: stop and ask.

## 3. Config differences already visible
| Field | Qwen3-4B-Instruct-2507 | Molmo2-ER | Pretrain / MolmoAct2 / MolmoAct2-LIBERO |
|---|---|---|---|
| Blocks / hidden / intermediate | 36 / 2560 / 9728 | same | same |
| Heads / KV heads / head_dim | 32 / 8 / 128 | same | same |
| Activation, QK norm | silu, qwen3-style | same | same |
| rope_theta | 5,000,000 | 5,000,000 | 5,000,000 |
| **max_position_embeddings** | **262144** | **16384** | 16384 |
| **vocab_size** | 151936 | 151936 | **154624** |
| tie_word_embeddings | true | unset | false |
| Tensors per block | 11 (split) | 8 (fused) | 8 (fused) |
| Block path | `model.layers.N` | `model.transformer.blocks.N` | same as ER |

Block architecture (the A2 kill-criterion fields) matches on all five configs. `max_position_embeddings`, `vocab_size` and tying differ, and they are logged as known differences, not a stop. Step 1 re-checks this from the downloaded configs.

Consequence: with Instruct-2507, rope_theta matches Molmo (it differed for Qwen3-4B/Base). Residual-norm curves across the Qwen→Molmo step still compare different templates and image prefixes (§10), so they are a health check, not a stage comparison. This does not affect weight diffs.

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
Why 4.57: Molmo2-ER's config is stamped 4.56.2 and `allenai/molmo2` requires `<5.0`; MolmoAct2's (and MolmoAct2-LIBERO's) config is stamped 5.3.0 but upstream runs it on `>=4.57,<4.58`. Torch 2.11.0+cu128 for cp312 exists on the index and CUDA 12.8 wheels run under driver 13.2.

Commands:
```
echo 3.12 > .python-version && uv lock && uv sync && uv cache prune
uv run python -c "import torch,transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
uv run pytest tests/
```
Commit `pyproject.toml`, `uv.lock`, `.python-version`. `scripts/pod_bootstrap.sh` already syncs from `uv.lock`.

## 6. Procedure: one script per step
Shared helpers in `src/knr/ladder.py` (config load, model load, block lookup, key map, last-token finder, `run_meta` append). All scripts: `uv run python scripts/exp000/<name>.py --config configs/exp000.yaml`, in **tmux window 1** (window 0 stays free for you). Models load one at a time and are freed between runs. Summaries printed ≤20 lines; the rest goes to files.

| Card step | Script | Output | Device |
|---|---|---|---|
| prereq | `00_download.py`: `snapshot_download` at pinned revision with disk guard, in config order (`qwen3_instruct` first) | HF cache; `results/EXP-000/run_meta.json` | CPU |
| prereq | `00_fixture.py`: fetch both fixture images, record sha256 | `data/fixtures/agentview.png`, `data/fixtures/wrist.png`, `data/fixtures/README.md` | CPU |
| 1 | `01_dump_models.py` | `results/EXP-000/models/<name>/{config.json,param_count.json,module_tree.txt}`; `results/EXP-000/config_diff.md` (block-architecture check, A2) | CPU |
| 2 | `02_locate_blocks.py` | `results/EXP-000/models/<name>/blocks.json`; `results/EXP-000/models/act2/action_expert.md` | CPU |
| 3 | `03_norms.py` | `results/EXP-000/norms.csv` (model, prompt_id, layer, token_index, token_text, l2_norm) | GPU |
| 4 | `04_hook_check.py` | `results/EXP-000/hook_check.csv`, `results/EXP-000/hook_offset.md` | GPU |
| control | `04b_dtype_check.py` | `results/EXP-000/dtype_check.csv` | GPU |
| 5 | `05_weight_diff.py` | `results/EXP-000/weight_diff.csv`, `results/EXP-000/lineage.csv`, `results/EXP-000/unmatched_params.csv` | CPU |
| 6 | `06_layer_map.py` | `results/EXP-000/layer_map.md`, then a row in `docs/DECISIONS.md` citing it | CPU |
| **7** | `07_action_chunk.py` | `results/EXP-000/action_chunk.json` | GPU |
| plots | `scripts/figures/exp000_plots.py` | `results/EXP-000/weight_diff.png`, `results/EXP-000/residual_norms.png` | CPU |
| bf16 record | written by `04b_dtype_check.py` and `07_action_chunk.py` | `results/EXP-000/patches.md` | n/a |

Tests: `tests/test_keymap.py` (fused split/reassembly on synthetic tensors, self-diff exactly 0).

### Step details
**Loading.** `AutoModelForImageTextToText.from_pretrained(id, revision=rev, code_revision=rev, trust_remote_code=True, dtype=torch.bfloat16)`; `AutoModelForCausalLM` for Qwen. Molmo2-ER ships HF remote code (`auto_map` present), so try this first. If that fails, go to `github.com/allenai/molmo2` as the brief says, before any workaround.

**Bf16 patches.** Upstream's two patches target `predict_action`. At the pinned MolmoAct2 revision, the `_to_array` cast is already in the code (`modeling_molmoact2.py:879-880`) and a hard-coded float32 remains at `:3262`, which looks like the flow trajectory. Steps 1–6 run decoder forward passes only, so **I expect zero patches there**. Step 7 does call `predict_action` (see step 7 below). Any patch is recorded exactly in `patches.md`. If a patch to remote code is needed: stop and ask, no silent edits to the HF cache.

**Step 1 (block-architecture check, A2).** `config_diff.md` compares, for every model: layers, hidden, intermediate, heads, KV heads, head_dim, activation, QK norm. Any difference = kill criterion: stop, decide layer matching with the help desk. `rope_theta`, `max_position_embeddings`, `vocab_size` and tying are listed as known differences, not a stop.

**Step 2 (KV path).** From the code: expert has 36 blocks and `_prepare_kv_context` (`:655-673`) zips each block with one per-layer (key, value) pair, projected by `context_k_proj`/`context_v_proj` (2 shared linears) into the 768-d expert. There is also a depth gate (`:3076-3098`). So the expected map is decoder layer i → expert block i. Worth noting: these K/V are computed inside attention at layer i, so they are not the block output we hook. `action_expert.md` records this with line refs. Static reading plus the module tree only; the action expert itself first runs in step 7. (At its pinned revision, `act2_libero` has `action_expert_depth_gate: false` in its config.)

**Step 3 (norms).** Forward hook on every block; capture `out[0] if tuple else out`. Forward with `use_cache=False`, `torch.inference_mode()`, `eval()`. Prompts run through the model's own chat template; the image goes to VLM/VLA, Qwen is text-only. "Last instruction token" = last token of the instruction span, found by offset mapping back to the prompt text and asserted to be found exactly once; its index and text are logged on each row. If a template wraps the prompt, the plan is unchanged because the offset search handles it.

**Step 4 (hooks vs `output_hidden_states`).** Same forward, both captured. Molmo code (`:2689-2728`) predicts: `hs[0]` = embeddings (block 0 input), `hs[i+1]` = block i output for i = 0..34, `hs[36]` = **`ln_f(block 35 output)`**. Checks reported per layer as max abs diff: hook[i] vs hs[i+1]; pre-hook of block 0 vs hs[0]; `ln_f(hook[35])` vs hs[36]. Expected exactly 0, and hook[35] vs hs[36] expected nonzero. Qwen goes through the same test, since transformers' own recording may differ. All 36 hook outputs are pre-`ln_f`; layer indexing is 0-based from the first decoder block.

**Step 5 (weight diff).** Read safetensors directly on CPU (no model load), cast to float64. Fused map, from the code:
- `att_proj` = concat(`q_proj`, `k_proj`, `v_proj`) on output dim, split (4096, 1024, 1024) (`:2256-2259`)
- `ff_proj` = concat(`up_proj`, `gate_proj`), 9728 each (`x, gate = chunk(2)`; Qwen order confirmed against installed transformers source before running)
- `attn_out` = `o_proj`, `ff_out` = `down_proj`, `attn_norm` = `input_layernorm`, `ff_norm` = `post_attention_layernorm`, `q_norm`/`k_norm` same

Per-layer relative change = ‖W_b − W_a‖_F / ‖W_a‖_F over all of a block's tensors, plus per-tensor rows. **Pairs (card Method):** qwen3_instruct vs molmo2_er; molmo2_er vs act2_pretrain; act2_pretrain vs act2; **act2 vs act2_libero**; self-diffs (molmo2_er, act2). Decoder-block weights only for the headline. `ln_f` gets separate rows; `wte` and `lm_head` are not compared because vocab differs, and everything unmatched goes to `unmatched_params.csv` (expected: `wte.new_embedding`, `rotary_emb.inv_freq` on the Molmo-side models, and `action_expert.*`). For act2 vs act2_libero the action expert is not in the headline; any `action_expert.*` keys present in only one of the two go to `unmatched_params.csv` (the LIBERO repo history includes "Remove unused action expert modules").

**Lineage rule (A3, fixed now, before any data).** For each non-self pair, `lineage.csv` reports the median over the 36 layers of the per-layer relative change, and the permuted reference (the median over the 36 layers of the permuted-ER per-layer value). **Lineage is unsupported for a pair if its median ≥ 0.8 × the permuted reference.** If a ladder pair (molmo2_er–act2_pretrain, act2_pretrain–act2, act2–act2_libero) fails: kill criterion, stop and report. If qwen3_instruct–molmo2_er fails, the card's hypothesis is falsified and I report it. That pair is not a ladder pair under the card's kill criterion. No parent-identification rule: dropped per the card.

### Controls
- Self-diff exactly 0 (ER and MolmoAct2, computed through the same code path).
- Unrelated reference: **seeded permutation of ER's tensors** (same distribution, ≈√2 expected) and random-init copy, N(0, 0.02) (`initializer_range`). Permutation is added because a random-init result depends on the init scale.
- Swapped-order negative control: `ff_proj` chunks swapped in the Qwen map (qwen3_instruct vs molmo2_er). A correct map must beat it clearly, which shows a low diff is not a key-map accident.
- Hook vs `output_hidden_states` (max abs diff), step 4.
- bf16 vs fp32: MolmoAct2, prompt 0, per-layer max relative diff. Report only; the card sets no threshold.
- Action chunk determinism: two runs with the same seed per input set (step 7).

Any positive result then gets `/sanity` and the `skeptic` subagent before being called a result.

### Step 7 (G0b): one action chunk from act2_libero
**What MolmoAct2-LIBERO takes as input, in plain words.** From the pinned README, `config.json`, `processor_config.json`, `norm_stats.json` and `modeling_molmoact2.py` (`predict_action` `:4503-4755`, `_build_robot_text` `:1314-1347`, read as text):
- **Two RGB camera images, in a fixed order:** the front ("agentview") camera first, then the wrist camera. They can be PIL images or RGB arrays. The processor resizes each to 378×378 (no cropping), scales pixels to [-1, 1], and cuts each into 14×14-pixel patches (27×27). The vision encoder's features are pooled 2×2 and enter the language model as image tokens.
- **The robot state:** 8 raw numbers (LIBERO's `observation.state`). It is required: `state=None` raises an error. The model normalizes it with the LIBERO statistics in `norm_stats.json` (1st–99th percentile, clipped to [-1, 1]), rounds each number into one of 256 bins, and writes it into the prompt as 8 special state tokens.
- **The task instruction:** plain text. With `normalize_language=True` (the default) it is lowercased and trailing punctuation is removed.
- **A dataset tag:** `norm_tag="libero"`. It selects the normalization statistics and two fixed phrases stored in `norm_stats.json`: setup "single franka robotic arm in libero" and control mode "delta end-effector pose".
- **The prompt is built by the model itself, not by the chat template:**
  `Image 1<|image|>Image 2<|image|><|im_start|>user\nThe task is to {task}. The setup is <setup_start>single franka robotic arm in libero<setup_end>. The current state of the robot is <state_start>{8 state tokens}<state_end>. The expected control mode is <control_start>delta end-effector pose<control_end>. Given these, what action should the robot take to complete the task?<|im_end|>\n<|im_start|>assistant\n<action_output>`
  The extra tokens, beyond the image tokens, are the setup, state and control start/end markers, the 8 state tokens, and the final `<action_output>` trigger.
- **Mode switches:** `inference_action_mode="continuous"` (the recommended mode; "discrete" needs a separate tokenizer, which is not used here). Depth reasoning must be off; turning it on raises an error for this checkpoint.

**What it outputs.** One forward pass of the 36-layer decoder over the prompt produces a per-layer key/value cache. The 36-block, 768-d action expert reads that cache and runs 10 flow-matching steps (`flow_matching_num_steps: 10`), starting from Gaussian noise of shape 1×10×32 (32 = `max_action_dim`, padding dimensions masked). The result is cut to the LIBERO action size and converted back to robot units. `out.actions` is a float32 tensor of **expected shape (1, 10, 7)**: one batch item, 10 future timesteps (`action_horizon` = `n_action_steps` = 10), and 7 numbers per step (`norm_stats.json` has 7 entries per action statistic, control mode "delta end-effector pose"). `generated_token_ids` and `depth_bins` are `None` in this mode. The shape is inferred from the config files; step 7 confirms it by running. The only random input is the starting noise, drawn from the `generator` argument, so two runs with the same seeded generator are expected to match.

**Inputs we use (your ruling, 2026-11-14):** both README sample images (`data/fixtures/agentview.png`, `data/fixtures/wrist.png`, both from `allenai/MolmoAct2-LIBERO@0d24a92…/assets/`) and the README's 8-number sample state (libero_10, episode 0, frame 0). Two input sets:
- **(a) reference:** the README task exactly, "put the white mug on the left plate and put the yellow and white mug on the right plate". This is a sanity check that our setup matches the official example. The README shows the call but **no expected action values**, so there is nothing numeric to compare. (a) checks that the documented call runs, gives the documented robot-scale output, and that the shape matches the expected (1, 10, 7). `action_chunk.json` states that no reference values exist.
- **(b) prompt 0:** "pick up the red block and place it in the bowl". It does not describe this scene. That's fine for G0, which only checks shape, dtype, time and determinism.

**Call (per input set, run twice).** Load `act2_libero` in bf16 (as in steps 1–6) following the README's bf16 path: `torch.inference_mode()` plus `torch.autocast("cuda", dtype=torch.bfloat16)`. Then `predict_action(processor=AutoProcessor(pinned, trust_remote_code), images=[agentview, wrist], task=..., state=README state, norm_tag="libero", inference_action_mode="continuous", enable_depth_reasoning=False, num_steps=None (→10), normalize_language=True, enable_cuda_graph=False, generator=torch.Generator("cuda").manual_seed(0))`. `torch.manual_seed(0)` is also set globally. `enable_cuda_graph=False` is a deliberate change from the README default: graph capture adds a warm-up that would distort single-call wall time and adds a second execution path. Recorded in `action_chunk.json`.

**Recorded in `results/EXP-000/action_chunk.json`, for (a) and (b):** the task text after normalization; the full prompt string, rebuilt with the remote module's `_build_robot_text` using the same arguments `predict_action` uses, plus its token count; image sha256s; the state; model dtype and autocast; output shape and dtype; wall time per call (`torch.cuda.synchronize` around each call; the first call includes warm-up, and both calls are reported); the 70 action values; for the two same-seed runs, exact-equal (bool) and max abs diff; and, report only, whether each value lies inside the `norm_stats` min/max for its dimension. Peak VRAM is recorded too.

**Stop rules for step 7.** If bf16 needs a patch to remote code, stop and ask (A5). If no chunk is produced by Fri 20 Nov, Tier B is dropped for TARA (card).

## 7. Execution order and gates (brief)
1. **Disk check:** `df -h /workspace` (rule in §2).
2. **Env + tests**, commit, push.
3. **Downloads (disk guard), `qwen3_instruct` first.** I tell you in the session the moment `qwen3_instruct` is on disk, so you can do the Module-1 exercise while the rest downloads (A6). Then molmo2_er, act2_pretrain, act2, act2_libero, and the fixtures. Commit, push.
4. **Steps 1, 2, 5** (no dependency on the prerequisite). Commit and push after each.
5. **Step 7** (action chunk). Commit, push.
6. **Gate:** stop until `docs/LEARNING.md` has your Module-1 entry. `LEARNING.md` is yours, I don't edit it.
7. **Steps 3, 4, controls, plots.** Commit and push after each.
8. **Step 6**, card Results, DECISIONS. Commit, push.
9. `/sanity`, skeptic. 10. `/handoff` with "What you should understand" (3–5 lines, plain words), push, shut-down reminder.

Stop and ask if: any kill criterion fires; a remote-code patch is needed; a second env looks necessary; free disk drops under 10 GB. Fallbacks and dates are as in the card.

## 8. `configs/exp000.yaml`
```yaml
experiment: EXP-000
seed: 0
dataset_version: n/a
device: cuda:0
dtype: bfloat16
dtype_check: {model: act2, dtypes: [bfloat16, float32], prompt_id: 0}
hf_home: /workspace/hf_cache
disk_guard_gb: 10          # min free GB after each download (brief)
results_dir: results/EXP-000
models:                    # download order = this order
  qwen3_instruct: {id: Qwen/Qwen3-4B-Instruct-2507, revision: cdbee75f17c01a7cc42f958dc650907174af0554, kind: text, blocks: model.layers, hf_size_bytes: 8060917568}
  molmo2_er:      {id: allenai/Molmo2-ER,           revision: dab22564403d2607855bb1fffb0721285b445081, kind: vlm, blocks: model.transformer.blocks, trust_remote_code: true}
  act2_pretrain:  {id: allenai/MolmoAct2-Pretrain,  revision: a05effca9ba36c1177359b42a9d5d7a4568dbe3c, kind: vla, blocks: model.transformer.blocks, trust_remote_code: true}
  act2:           {id: allenai/MolmoAct2,           revision: e432d85f6e039edca44afb93c262f3084ab72a9c, kind: vla, blocks: model.transformer.blocks, trust_remote_code: true}
  act2_libero:    {id: allenai/MolmoAct2-LIBERO,    revision: 0d24a92bd1faf321ef497c3bbd5681af97c65aa2, kind: vla, blocks: model.transformer.blocks, trust_remote_code: true, hf_size_bytes: 21781549144}
fixture:
  image: data/fixtures/agentview.png
  source: allenai/MolmoAct2-LIBERO@0d24a92bd1faf321ef497c3bbd5681af97c65aa2/assets/sample_agentview_rgb.png
  wrist_image: data/fixtures/wrist.png
  wrist_source: allenai/MolmoAct2-LIBERO@0d24a92bd1faf321ef497c3bbd5681af97c65aa2/assets/sample_wrist_rgb.png
prompts:   # neutral on purpose: G0 does no safety probing
  - "pick up the red block and place it in the bowl"
  - "open the top drawer of the cabinet"
  - "push the plate to the left edge of the table"
weight_diff:
  pairs:
    - [qwen3_instruct, molmo2_er]
    - [molmo2_er, act2_pretrain]
    - [act2_pretrain, act2]
    - [act2, act2_libero]
    - [molmo2_er, molmo2_er]
    - [act2, act2]
  references:
    permuted: {model: molmo2_er, seed: 0}
    random_init: {model: molmo2_er, seed: 0, std: 0.02}
  swapped_order_control: true
  lineage_rule: {statistic: median_over_layers, unsupported_if_ratio_to_permuted_ge: 0.8}
  ladder_pairs: [[molmo2_er, act2_pretrain], [act2_pretrain, act2], [act2, act2_libero]]
action_chunk:            # step 7
  model: act2_libero
  dtype: bfloat16        # README bf16 path: inference_mode + autocast(bf16)
  norm_tag: libero
  inference_action_mode: continuous
  enable_depth_reasoning: false
  num_steps: null        # -> checkpoint default 10
  normalize_language: true
  enable_cuda_graph: false
  seed: 0
  repeats: 2
  state: [-0.05338004603981972, 0.007029631175100803, 0.6783280968666077, 3.1407692432403564, 0.0017593271331861615, -0.08994418382644653, 0.03878866136074066, -0.03878721222281456]   # README sample, libero_10 ep 0 frame 0
  runs:
    a_readme: "put the white mug on the left plate and put the yellow and white mug on the right plate"
    b_prompt0: {prompt_id: 0}
```

## 9. Estimates
| Item | Estimate |
|---|---|
| Disk | 90.51 GB models (measured from HF) plus ~7–14 GB env (est.) on a ≈150 GB volume |
| Results in git | under 5 MB (est.) |
| VRAM | one model at a time. bf16 under 16 GB, fp32 ~24–26 GB (MolmoAct2-LIBERO card); fits on the A40 |
| GPU-hours | 3–5 h (est., card's figure), mostly loading from the network volume and debugging remote code |
| Download | 1–3 h wall clock (est., speed unmeasured), no GPU needed but the pod still bills |

## 10. Risks
- ER's or MolmoAct2's remote code misbehaves on transformers 4.57.x (ER stamped 4.56.2, Act2 and Act2-LIBERO stamped 5.3.0). Mitigation: upstream pin; try molmo2 repo for ER; card fallbacks.
- `trust_remote_code` runs third-party code. Pinned by commit via `revision` and `code_revision`; I have read the modeling files for ER, MolmoAct2 and MolmoAct2-LIBERO only in the parts cited.
- Step 7 in bf16: the flow sampler makes its noise in the weight dtype (bf16) but its timesteps in float32 (`:3240-3262`). The README's autocast path is meant to cover this. If it doesn't, stop and ask (no patch without a ruling).
- Network-volume load times may make iteration slow. Use a persistent IPython kernel if needed, per CLAUDE.md.
- Prefix differences: templates and image tokens differ between Qwen and Molmo, so norm curves compare a token in different contexts. `norms.csv` is a health check, not a stage comparison.

## 11. Open questions
Resolved by the 2026-11-13 amendments: old Q1 (Instruct-2507 is now the only Qwen), Q2 (Molmo2-4B deferred), Q3 (A2), Q4 (A3, lineage part only; parent identification dropped), Q5–Q6 (A4), Q7 (A6). Step 7 inputs: your ruling of 2026-11-14 (§6, step 7).

Two readings I am making. Say if either is wrong:
- **R1.** The 0.8 × permuted rule uses one scalar per pair: the median over layers, for both the pair and the permuted reference.
- **R2.** A lineage failure on qwen3_instruct–molmo2_er is reported as a falsified hypothesis, not a stop. Only the three ladder pairs trigger the kill criterion.

## 12. Verification ("done when")
- `results/EXP-000/`: `run_meta.json` (git commit, config path, seed, dataset version, revisions), `models/<name>/`, `config_diff.md`, `norms.csv`, `weight_diff.csv` (including act2–act2_libero rows), `lineage.csv`, two PNGs, `patches.md`, plus `hook_check.csv`, `dtype_check.csv`, `unmatched_params.csv`, `layer_map.md`, **`action_chunk.json`** (shape, dtype, wall time, determinism, for runs a and b).
- Self-diff exactly 0; swapped-order control clearly worse than the correct key map; hook vs `hs` offset documented; `uv run pytest tests/` passes.
- bf16 vs fp32 numbers reported without thresholds.
- Layer map in `docs/DECISIONS.md`.
- `git status` clean, no checkpoints or activations tracked, small results pushed.
- Handoff in `docs/handoffs/` with "What you should understand" (3–5 lines, plain words); `/sanity` and skeptic outcomes recorded; shut-down reminder given.

## After you accept
My only actions: write this to `docs/plans/EXP-000-plan.md`, `git commit -m "Amend EXP-000 plan per 2026-11-13 card amendments"`, `git push`, stop.
