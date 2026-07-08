#!/usr/bin/env bash
set -euo pipefail

# Run from /workspace/HyLar-smoke-repro on RunPod.
# Requires the benchmark parquet files to exist under BENCHMARK_BASE.

export HF_HOME=${HF_HOME:-/workspace/hf_cache}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/workspace/hf_cache/datasets}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/workspace/.cache}
export BENCHMARK_BASE=${BENCHMARK_BASE:-/workspace/benchmark}
export PYTHONPATH=$(pwd)/SFT

MODEL_PATH=${MODEL_PATH:-TencentBAC/HyLaR-Qwen2.5-VL-7B}
DATASET_NAME=${DATASET_NAME:-V_star}
NUM_SAMPLES=${NUM_SAMPLES:-100}
NUM_GPUS=${NUM_GPUS:-2}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
MAX_LATENT_STEPS=${MAX_LATENT_STEPS:-32}
MIN_TOKEN=${MIN_TOKEN:-128}
MAX_TOKEN=${MAX_TOKEN:-5120}
OUTPUT_ROOT=${OUTPUT_ROOT:-/workspace/outputs/metric_subset}
OUTPUT_PATH=${OUTPUT_PATH:-${OUTPUT_ROOT}/${DATASET_NAME}_n${NUM_SAMPLES}}

mkdir -p "$OUTPUT_PATH"

echo "MODEL_PATH=$MODEL_PATH"
echo "DATASET_NAME=$DATASET_NAME"
echo "BENCHMARK_BASE=$BENCHMARK_BASE"
echo "NUM_SAMPLES=$NUM_SAMPLES"
echo "NUM_GPUS=$NUM_GPUS"
echo "OUTPUT_PATH=$OUTPUT_PATH"

python Evaluate/eval_HyLar.py \
  --model_path "$MODEL_PATH" \
  --dataset_name "$DATASET_NAME" \
  --output_path "$OUTPUT_PATH" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --image_min_pixels $((MIN_TOKEN * 28 * 28)) \
  --image_max_pixels $((MAX_TOKEN * 28 * 28)) \
  --num_gpus "$NUM_GPUS" \
  --max_latent_steps "$MAX_LATENT_STEPS" \
  --num_samples "$NUM_SAMPLES"

python runpod_smoke/score_eval_exact.py \
  --input_path "$OUTPUT_PATH/eval_results.json" \
  --output_path "$OUTPUT_PATH/eval_exact_score.json"

echo "Preliminary metric:"
cat "$OUTPUT_PATH/eval_exact_score.json"
