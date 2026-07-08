#!/usr/bin/env bash
set -euo pipefail

# Run from /workspace/HyLar on the RunPod machine after dependencies are ready.

export HF_HOME=${HF_HOME:-/workspace/hf_cache}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-/workspace/hf_cache}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/workspace/hf_cache/datasets}
export PYTHONPATH=$(pwd)/SFT

SMOKE_DATA=${SMOKE_DATA:-/workspace/benchmark/smoke/smoke.parquet}
MODEL_PATH=${MODEL_PATH:-TencentBAC/HyLaR-Qwen2.5-VL-7B}
OUTPUT_PATH=${OUTPUT_PATH:-/workspace/outputs/eval_smoke}

python runpod_smoke/create_eval_smoke_dataset.py --output "$SMOKE_DATA"

python Evaluate/eval_HyLar.py \
  --model_path "$MODEL_PATH" \
  --data_path "$SMOKE_DATA" \
  --output_path "$OUTPUT_PATH" \
  --num_gpus 1 \
  --num_samples 1 \
  --max_new_tokens 256 \
  --max_latent_steps 32

