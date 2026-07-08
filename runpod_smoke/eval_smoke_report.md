# HyLaR Eval Smoke Report

Date: 2026-07-07

## Goal

Before attempting Stage 1 SFT reproduction, verify that a RunPod environment can
load the official HyLaR checkpoint and run latent-canvas inference end to end.

This smoke test intentionally uses a one-row synthetic image QA dataset rather
than a full benchmark.

## Pod

```text
Provider: RunPod
GPU: 1x NVIDIA A100-SXM4-80GB
vCPU: 16
RAM: 250GB
Container disk: 80GB
Workspace mount: /workspace
Template: Runpod Pytorch 2.8.0
```

Initial checks:

```text
NVIDIA-SMI: 580.159.04
Driver: 580.159.04
CUDA shown by nvidia-smi: 13.0
Torch: 2.8.0+cu128
Torch CUDA runtime: 12.8
GPU: NVIDIA A100-SXM4-80GB
```

## Directory Setup

```bash
cd /workspace
mkdir -p hf_cache data benchmark outputs

export HF_HOME=/workspace/hf_cache
export TRANSFORMERS_CACHE=/workspace/hf_cache
export HF_DATASETS_CACHE=/workspace/hf_cache/datasets
export XDG_CACHE_HOME=/workspace/.cache
```

Repo:

```bash
cd /workspace
git clone https://github.com/EthenCheng/HyLar.git
cd HyLar
```

## Dependencies

Base template initially had:

```text
Python: 3.12.3
Torch: 2.8.0+cu128
Transformers: 5.13.0
```

Installed basic eval dependencies:

```bash
pip install -U pip
pip install transformers accelerate datasets pandas pillow qwen-vl-utils einops peft pyarrow
```

Installed FlashAttention with `/tmp` cache to avoid a pip cross-device-link
issue:

```bash
mkdir -p /tmp/pip_cache /tmp/pip_tmp
export PIP_CACHE_DIR=/tmp/pip_cache
export TMPDIR=/tmp/pip_tmp
pip install flash-attn --no-build-isolation --no-cache-dir
```

Result:

```text
flash-attn ok 2.8.3.post1
```

## Issue 1: Transformers 5.x Was Too New

The first eval attempt used `transformers 5.13.0`. The checkpoint downloaded
and the script launched, but model loading reported many missing/unexpected keys:

```text
model.layers.{0...27}.*                         | UNEXPECTED
model.embed_tokens.weight                       | UNEXPECTED
model.language_model.layers.{0...27}.*          | MISSING
model.language_model.embed_tokens.weight        | MISSING
```

Interpretation:

HyLaR's official checkpoint and local monkey-patch code expect the older
Qwen2.5-VL module naming layout (`model.layers.*`). Transformers 5.x expects a
newer layout (`model.language_model.layers.*`), so the core LLM weights do not
load into the intended modules.

Fix:

```bash
pip install --force-reinstall --no-deps "transformers==4.51.3"
pip install --force-reinstall "tokenizers>=0.21,<0.22"
```

Final versions:

```text
transformers 4.51.3
tokenizers 0.21.4
```

## Issue 2: Extra `mm_token_type_ids`

The first eval attempt also failed per sample with:

```text
The following `model_kwargs` are not used by the model: ['mm_token_type_ids']
```

Fix:

In `Evaluate/eval_HyLar.py`, remove this key after processor output:

```python
inputs.pop("mm_token_type_ids", None)
```

This patch has been recorded in the local repo version.

## Synthetic Dataset

Created a one-row parquet dataset:

```text
Path: /workspace/benchmark/smoke/smoke.parquet
Columns: question, solution, images
Image: 256x256 white background with a red square
Question: What color is the large square in the image? Answer with one word.
Solution: RED
```

Equivalent creation script is in:

```text
runpod_smoke/create_eval_smoke_dataset.py
```

## Eval Command

```bash
export HF_HOME=/workspace/hf_cache
unset TRANSFORMERS_CACHE
export HF_DATASETS_CACHE=/workspace/hf_cache/datasets
export PYTHONPATH=$(pwd)/SFT

python Evaluate/eval_HyLar.py \
  --model_path TencentBAC/HyLaR-Qwen2.5-VL-7B \
  --data_path /workspace/benchmark/smoke/smoke.parquet \
  --output_path /workspace/outputs/eval_smoke_v2 \
  --num_gpus 1 \
  --num_samples 1 \
  --max_new_tokens 256 \
  --max_latent_steps 32
```

## Result

The patched environment successfully loaded the official checkpoint and generated
a response.

Output file:

```text
/workspace/outputs/eval_smoke_v2/eval_results.json
```

Result JSON:

```json
{
  "total": 1,
  "num_gpus": 1,
  "dataset_name": "custom",
  "model_path": "TencentBAC/HyLaR-Qwen2.5-VL-7B",
  "data_path": "/workspace/benchmark/smoke/smoke.parquet",
  "results": [
    {
      "idx": 0,
      "question": "What color is the large square in the image? Answer with one word.",
      "gt_answer": "RED",
      "response": "Red.<|im_end|>"
    }
  ]
}
```

## What This Confirms

- RunPod 1x A100 SXM can run HyLaR eval smoke.
- FlashAttention works on the Runpod Pytorch 2.8.0 template after cache fix.
- Official HyLaR checkpoint downloads and loads correctly with Transformers 4.51.3.
- The local eval data schema works: `question`, `solution`, `images`.
- HyLaR generation works on a synthetic visual QA example.

## Status for Progress Report

Eval smoke is complete and passing.

```text
Result: PASS
Checkpoint: TencentBAC/HyLaR-Qwen2.5-VL-7B
Dataset: 1 synthetic image-QA example
Expected answer: RED
Generated answer: Red.<|im_end|>
Main fixes required:
  - pin transformers to 4.51.3
  - pin tokenizers to 0.21.x
  - drop unused mm_token_type_ids from eval inputs
```

## Next Steps

1. Run eval on a small slice of an official benchmark, such as V*.
2. Compare smoke output format against the official benchmark evaluator.
3. Keep the dependency pins before scaling evaluation.

Local helper scripts added after this eval smoke:

```text
runpod_smoke/stage1_collator_smoke.py
runpod_smoke/stage1_forward_smoke.py
runpod_smoke/train_stage1_tiny.sh
```
