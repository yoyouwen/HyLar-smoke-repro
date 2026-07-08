# HyLaR Smoke Reproduction Progress Summary

Date: 2026-07-07

## Environment

```text
Provider: RunPod
GPU: 1x NVIDIA A100-SXM4-80GB
vCPU: 16
RAM: 250GB
Container disk: 80GB
Template: Runpod Pytorch 2.8.0
Python: 3.12.3
Torch: 2.8.0+cu128
Transformers: 4.51.3
Tokenizers: 0.21.4
FlashAttention: 2.8.3.post1
```

## Eval Smoke

```text
Status: PASS
Checkpoint: TencentBAC/HyLaR-Qwen2.5-VL-7B
Dataset: 1 synthetic image-QA example
Question: What color is the large square in the image?
Expected answer: RED
Generated answer: Red.<|im_end|>
Output: /workspace/outputs/eval_smoke_v2/eval_results.json
```

This confirms the official HyLaR checkpoint can be loaded and used for
latent-canvas inference on the RunPod environment.

Compatibility fixes:

```text
1. Pin transformers to 4.51.3.
2. Pin tokenizers to 0.21.x.
3. Drop unused mm_token_type_ids from eval processor outputs.
4. Install flash-attn with pip cache/TMPDIR on /tmp to avoid cross-device-link errors.
```

## Stage 1 Smoke

```text
Stage 1 collator smoke: PASS
Stage 1 forward/loss smoke: PASS
Stage 1 backward smoke: PASS
Stage 1 Trainer 1-step smoke: PASS
```

Trainer smoke settings:

```text
Model: Qwen/Qwen2.5-VL-7B-Instruct
Canvas encoder: google/siglip2-so400m-patch14-384
Dataset: /workspace/data/hylar_stage1_tiny/smoke/train.parquet
Rows: 2 synthetic Zebra-CoT-style examples
Max steps: 1
Batch size: 1
Canvas tokens: 16
Frozen: LLM, original vision tower, original merger
Train target: canvas-side modules
```

Observed Trainer output:

```text
loss: 18.076
grad_norm: 284.0
train_runtime: 1.6817s
train_loss: 18.07600975036621
final full-model save: skipped with HYLAR_SKIP_FINAL_SAVE=1
```

This confirms the Stage 1 path from synthetic sample to `train_canvas.py`
Trainer optimizer step is runnable on 1x A100.

## Current Limitations

```text
1. These are smoke tests, not full metric reproduction.
2. Stage 1 used synthetic data, not the full Zebra-CoT corpus.
3. Stage 1 smoke froze the base LLM/vision modules and trained only canvas-side modules.
4. Full 7B model saving hit RunPod disk quota, so smoke runs skip final full-model serialization.
```

## Recommended Next Steps

```text
1. Add/save a canvas-only checkpoint path for small Stage 1 runs.
2. Run Stage 1 on a small real-data subset, for example 50-200 examples.
3. Run eval before and after the small Stage 1 run.
4. Scale to 4x A100 only after the small subset pipeline is stable.
```
