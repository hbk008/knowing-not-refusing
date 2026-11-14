# EXP-000 step 1: config comparison

Written by `scripts/exp000/01_dump_models.py` from each pinned `config.json`.

## Block architecture (kill criterion A2)

| field | qwen3_instruct | molmo2_er | act2_pretrain | act2 | act2_libero |
|---|---|---|---|---|---|
| num_hidden_layers | 36 | 36 | 36 | 36 | 36 |
| hidden_size | 2560 | 2560 | 2560 | 2560 | 2560 |
| intermediate_size | 9728 | 9728 | 9728 | 9728 | 9728 |
| num_attention_heads | 32 | 32 | 32 | 32 | 32 |
| num_key_value_heads | 8 | 8 | 8 | 8 | 8 |
| head_dim | 128 | 128 | 128 | 128 | 128 |
| hidden_act | silu | silu | silu | silu | silu |
| qk_norm | qwen3 | qwen3 | qwen3 | qwen3 | qwen3 |

**Verdict: MATCH on all models**

## Known differences (logged, not a stop)

| field | qwen3_instruct | molmo2_er | act2_pretrain | act2 | act2_libero |
|---|---|---|---|---|---|
| rope_theta | 5000000 | 5000000.0 | 5000000.0 | 5000000.0 | 5000000.0 |
| max_position_embeddings | 262144 | 16384 | 16384 | 16384 | 16384 |
| vocab_size | 151936 | 151936 | 154624 | 154624 | 154624 |
| tie_word_embeddings | True | False | False | False | False |
