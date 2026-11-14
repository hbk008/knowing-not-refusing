# EXP-000 patches to remote code

No remote code (HF cache) has been edited. Workarounds live in our own code only.

## Steps 1-6: act2_pretrain config on transformers 4.57.6 (approved by maintainer 2026-11-14)

- Cause: `allenai/MolmoAct2-Pretrain@a05effca` `configuration_molmoact2.py:433` sets `action_expert_config = None`
  (`add_action_expert: false`) while `sub_configs` still lists it. transformers 4.57.6 then fails in two places:
  1. `PretrainedConfig.to_diff_dict` -> `recursive_diff_dict(None, ...)` (`configuration_utils.py:1347`), reached from
     `from_dict`'s `logger.info(f"Model config {config}")`, so `AutoConfig.from_pretrained` fails.
  2. `modeling_utils._get_dtype` (`:1268`) sets `.dtype` on every sub-config when `dtype` is a `torch.dtype`.
- Fix 1 (runtime shim, `src/knr/ladder.py:install_config_shim`, tested in `tests/test_config_shim.py`): during
  `to_diff_dict` only, None-valued sub-configs are hidden from `sub_configs`, so they serialize as plain `None`.
  Config printing/serialization only.
- Fix 2 (call argument, `src/knr/ladder.py:load_model`): `dtype` is passed in transformers' documented dict form
  `{"": dt, <each non-None sub-config>: dt}`. For models without a None sub-config this equals `dtype=dt`.
- Neither touches weights or the forward pass. Load check (maintainer condition):
  `results/EXP-000/models/act2_pretrain/load_report.json`: 0 missing, 0 unexpected, 0 mismatched keys;
  0 decoder-block keys affected.
## Step 7 (act2_libero predict_action)

No remote-code patches. predict_action ran on the pinned remote code unchanged (bf16 weights, inference_mode + autocast(bf16), as in the README).

- Call argument: `AutoProcessor.from_pretrained(..., extra_special_tokens={})`, because `tokenizer_config.json` stores `extra_special_tokens` as a list (transformers 5.x format) and 4.57.6 expects a dict (`tokenization_utils_base.py:1210`). Same argument as upstream `allenai/molmoact2@6070080` `examples/droid/host_server_droid.py:145`. Special-token ids checked against config: see `action_chunk.json` `special_token_id_check`.
- Upstream's two bf16 code patches (trajectory dtype, `_to_array` cast) are already present in the pinned revision (`modeling_molmoact2.py:879-880`, `:3239`); upstream's input-cast instance patch was not used (autocast path).
