#!/usr/bin/env bash
set -euo pipefail

# Run from /workspace/HyLar on the RunPod machine.

mkdir -p /workspace/hf_cache /workspace/data /workspace/benchmark /workspace/outputs

export HF_HOME=/workspace/hf_cache
export TRANSFORMERS_CACHE=/workspace/hf_cache
export HF_DATASETS_CACHE=/workspace/hf_cache/datasets
export XDG_CACHE_HOME=/workspace/.cache

python --version
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0))
PY

pip install -U pip
pip install "transformers==4.51.3" accelerate datasets pandas pillow qwen-vl-utils einops peft pyarrow

mkdir -p /tmp/pip_cache /tmp/pip_tmp
export PIP_CACHE_DIR=/tmp/pip_cache
export TMPDIR=/tmp/pip_tmp
pip install flash-attn --no-build-isolation --no-cache-dir

python - <<'PY'
import flash_attn
print("flash-attn ok", flash_attn.__version__)
PY
