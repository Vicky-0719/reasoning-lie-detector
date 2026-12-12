#!/usr/bin/env bash
set -euo pipefail

# Example one-command A100 experiment launcher
# Usage: CUDA_VISIBLE_DEVICES=1 bash scripts/run_a100_experiment.sh Qwen/Qwen3-8B 100

MODEL="${1:-Qwen/Qwen3-8B}"
N_FACTS="${2:-60}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

"${PYTHON_BIN}" -m src.vllm_runner \
  --model "${MODEL}" \
  --n-facts "${N_FACTS}" \
  --candidate-facts "$((N_FACTS * 2 + 40))" \
  --gpu-memory-utilization 0.60 \
  --max-model-len 4096 \
  --enforce-eager \
  --think-max-tokens 1024 \
  --nonthink-max-tokens 64 \
  --modes nonthinking thinking
