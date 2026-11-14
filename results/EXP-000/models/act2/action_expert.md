# act2 action expert: KV path (static reading)

Source: `allenai/MolmoAct2@e432d85f6e039edca44afb93c262f3084ab72a9c` `modeling_molmoact2.py`; module tree from a meta-device build.
Written by `scripts/exp000/02_locate_blocks.py`. The action expert is not run in steps 1-6.

- Decoder: `model.transformer.blocks`, 36 blocks of `MolmoAct2DecoderLayer`.
- Action expert: `model.action_expert`, 36 blocks of `ActionExpertBlock`, 577.6M params; children: time_embed, action_embed, context_k_proj, context_v_proj, context_norm, blocks, final_layer.
- Conditioning: the decoder's per-layer (key, value) cache is extracted and zipped with the expert's blocks one-to-one, so decoder layer i feeds expert block i (expected map i -> i).
- These K/V are computed inside decoder attention at layer i (after att_proj, q/k norm, RoPE on K), so they are not the block output that our residual-stream hooks capture.

Line references (1-based) in the pinned file:

- _prepare_kv_context: [655]
- zip(self.blocks, encoder_kv_states): [665]
- context_k_proj / context_v_proj: [567, 570]
- _extract_kv_states: [2891]
- depth gate (_depth_gate_from_condition): [3020]
- LanguageModelMLP chunk(2): [2353]
- att_proj split (fused_dims): [2260]
