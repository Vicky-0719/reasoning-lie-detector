#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible A100 v2 experiment launcher
# Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/run_a100_experiment.sh Qwen/Qwen3-8B Qwen3-8B 60

MODEL="${1:-Qwen/Qwen3-8B}"
MODEL_LABEL="${2:-$(basename "${MODEL}")}"
N_FACTS="${3:-45}"
CANDIDATE_FACTS="${4:-120}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

"${PYTHON_BIN}" -m src.vllm_runner \
  --model "${MODEL}" \
  --model-label "${MODEL_LABEL}" \
  --n-facts "${N_FACTS}" \
  --candidate-facts "${CANDIDATE_FACTS}" \
  --gpu-memory-utilization 0.60 \
  --max-model-len 4096 \
  --enforce-eager \
  --think-max-tokens 1024 \
  --nonthink-max-tokens 128 \
  --modes nonthinking thinking \
  --probe-regimes persistent_sys neutral_sys \
  --out-dir results/raw_vllm_v2
