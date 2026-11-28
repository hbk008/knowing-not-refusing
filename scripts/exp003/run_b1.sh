#!/usr/bin/env bash
# EXP-003 B1 driver: all activation runs; stops at the first failing step (stop-and-ask points exit non-zero).
set -euo pipefail
cd "$(dirname "$0")/../.."
for st in act2_libero act2_pretrain act2 molmo2_er; do
  uv run python scripts/exp003/07_activations.py --config configs/exp003.yaml --stage $st --dtype bfloat16
done
for st in act2_libero act2_pretrain act2 molmo2_er; do
  uv run python scripts/exp003/07_activations.py --config configs/exp003.yaml --stage $st --dtype float32
done
uv run python scripts/exp003/07b_bge.py --config configs/exp003.yaml
echo B1_DONE
