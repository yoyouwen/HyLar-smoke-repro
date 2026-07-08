# HyLaR Stage 1 Smoke Report

Date: 2026-07-07

## Goal

Verify that the Stage 1 SFT code path can run on a single RunPod A100 before
attempting larger reproduction.

This uses synthetic smoke data, not the real Zebra-CoT training corpus and not a
quality reproduction.

## Environment

Same pod as eval smoke:

```text
GPU: 1x NVIDIA A100-SXM4-80GB
Python: 3.12.3
Torch: 2.8.0+cu128
Transformers: 4.51.3
Tokenizers: 0.21.4
FlashAttention: 2.8.3.post1
```

Important compatibility notes:

- RunPod template default `transformers 5.13.0` was too new for HyLaR/Qwen2.5-VL
  checkpoint naming. Pin to `transformers==4.51.3`.
- Pin `tokenizers` to `>=0.21,<0.22`.
- If `HF_HUB_ENABLE_HF_TRANSFER=1` is set, either install `hf_transfer` or unset
  the variable.

## Stage 1 Collator Smoke

Command:

```bash
python runpod_smoke/stage1_collator_smoke.py \
  --model_id Qwen/Qwen2.5-VL-7B-Instruct \
  --canvas_encoder google/siglip2-so400m-patch14-384 \
  --canvas_token_num 16 \
  --max_tokens 1024
```

Initial issue:

`AutoProcessor` failed to recognize `Qwen/Qwen2.5-VL-7B-Instruct` despite a
valid config. Inspecting `config.json` showed:

```text
model_type: qwen2_5_vl
architectures: ['Qwen2_5_VLForConditionalGeneration']
transformers_version: 4.41.2
```

Fix:

Clear the stale/bad local HuggingFace cache for the Qwen base model:

```bash
rm -rf /workspace/hf_cache/hub/models--Qwen--Qwen2.5-VL-7B-Instruct
```

Successful collator output:

```text
Stage 1 collator smoke OK
input_ids: (1, 225)
attention_mask: (1, 225)
pixel_values: (576, 1176)
image_grid_thw: (1, 3)
labels: (1, 225)
canvas_image_mask: (1, 225)
canvas_pixel_values: (1, 3, 384, 384)
canvas_id: 151665
canvas token count: 16
canvas_image_mask count: 16
```

Interpretation:

- original user image is processed into Qwen image features
- assistant reasoning image is separated into `canvas_pixel_values`
- the reasoning image placeholder is replaced by exactly 16 `<|canvas|>` tokens
- `canvas_image_mask` marks exactly those 16 canvas positions

## Stage 1 Forward/Loss Smoke

Command:

```bash
python runpod_smoke/stage1_forward_smoke.py \
  --model_id Qwen/Qwen2.5-VL-7B-Instruct \
  --canvas_encoder google/siglip2-so400m-patch14-384 \
  --canvas_token_num 16 \
  --max_tokens 1024 \
  --attn flash_attention_2
```

Downloads:

- Qwen/Qwen2.5-VL-7B-Instruct base model shards, about 16.6GB
- google/siglip2-so400m-patch14-384, about 4.54GB

Successful output:

```text
Stage 1 forward smoke OK
input_ids: (1, 225)
canvas_embedding: (1, 16, 3584)
outputs.hidden_states: (1, 225, 3584)
outputs.inputs_embeds: (1, 225, 3584)
canvas positions: 16
canvas_image_mask: 16
ce_loss: 6.049354553222656
canvas_loss: 18.75
total_loss: 15.424354553222656
```

Interpretation:

- base Qwen2.5-VL-7B loads successfully
- SigLIP2 canvas extractor loads successfully
- compressed canvas embedding has expected shape `[B, 16, hidden_dim]`
- hidden-state and input-embedding tensors align
- CE loss is finite
- canvas MSE loss is finite
- total Stage 1 objective is finite

## What This Confirms

The following Stage 1 code path works on 1x A100:

```text
synthetic Zebra-CoT-style sample
  -> CanvasDataCollator
  -> Qwen user image processing
  -> assistant reasoning image extraction
  -> SigLIP2 + learnable compressor + projection
  -> canvas embedding injection into inputs_embeds
  -> patched Qwen2.5-VL forward
  -> CE loss + canvas MSE loss
```

This is enough to proceed to a one-step backward smoke or a tiny training run.

## Stage 1 Backward Smoke

Command:

```bash
python runpod_smoke/stage1_forward_smoke.py \
  --model_id Qwen/Qwen2.5-VL-7B-Instruct \
  --canvas_encoder google/siglip2-so400m-patch14-384 \
  --canvas_token_num 16 \
  --max_tokens 1024 \
  --attn flash_attention_2 \
  --backward
```

Successful output:

```text
Stage 1 forward smoke OK
input_ids: (1, 225)
canvas_embedding: (1, 16, 3584)
outputs.hidden_states: (1, 225, 3584)
outputs.inputs_embeds: (1, 225, 3584)
canvas positions: 16
canvas_image_mask: 16
ce_loss: 6.11380672454834
canvas_loss: 16.875
total_loss: 14.55130672454834
backward: ok
```

Interpretation:

- total Stage 1 loss supports backpropagation on a single synthetic example
- gradient path through the patched Qwen forward and canvas extractor is intact
- the single-A100 pod is sufficient for one-sample Stage 1 backward debugging

The FlashAttention warning about model initialization on CPU appeared again, but
did not block execution because the script moves the model to CUDA before the
actual forward pass.

## Stage 1 Trainer Entrypoint Smoke

After collator, forward, and backward smoke tests passed, we ran the actual
`SFT/src/train/train_canvas.py` entrypoint for one Trainer step.

Command:

```bash
bash runpod_smoke/train_stage1_tiny.sh
```

The script creates:

```text
/workspace/data/hylar_stage1_tiny/smoke/train.parquet
```

Tiny train settings:

```text
Model: Qwen/Qwen2.5-VL-7B-Instruct
Canvas encoder: google/siglip2-so400m-patch14-384
Rows: 2
Max steps: 1
Per-device train batch size: 1
Canvas tokens: 16
Frozen modules: LLM, original vision tower, original merger
Train target: canvas-side modules only
Final full-model save: skipped with HYLAR_SKIP_FINAL_SAVE=1
```

Successful output:

```text
{'loss': 18.076, 'grad_norm': 284.0, 'learning_rate': 1e-05, 'epoch': 0.5}
{'train_runtime': 1.6817, 'train_samples_per_second': 0.595, 'train_steps_per_second': 0.595, 'train_loss': 18.07600975036621, 'epoch': 0.5}
Skipping final full-model save because HYLAR_SKIP_FINAL_SAVE=1.
```

Interpretation:

- `train_canvas.py` launches successfully on the RunPod environment.
- The local Stage 1 dataset directory layout works with the repo loader.
- `CanvasSFTTrainer.compute_loss` runs through the real Trainer path.
- One optimizer step completes successfully.
- The final failure from the first attempt was only disk quota during full 7B
  model serialization, not a training failure.

The full-model save is intentionally skipped for this smoke run because saving
the entire 7B model hit RunPod disk quota:

```text
safetensors._safetensors_rust.SafetensorError:
Error while serializing: I/O error: Disk quota exceeded (os error 122)
```

For real Stage 1 reproduction we should save only the needed trainable canvas
state or use a larger persistent volume/checkpoint layout.

## Current Status

```text
Eval smoke: PASS
Stage 1 collator smoke: PASS
Stage 1 forward/loss smoke: PASS
Stage 1 backward smoke: PASS
Stage 1 Trainer 1-step smoke: PASS
```

This confirms the code path from synthetic Stage 1 sample to Trainer optimizer
step is runnable on the 1x A100 RunPod setup.

## Next Steps

1. Add a canvas-only checkpoint save path for smoke/small runs.
2. Run a small Stage 1 train on a larger synthetic or subset dataset, for
   example 50-200 rows and tens to hundreds of steps.
3. Run eval before and after the small Stage 1 run to verify the output path.
4. Later, scale to 4 GPU with reduced settings:

```bash
NUM_DEVICES=4
BATCH_PER_DEVICE=1
GLOBAL_BATCH_SIZE=64
GRAD_ACCUM_STEPS=16
MAX_TOKEN=4096
```

Helper files prepared for the Trainer-entrypoint smoke:

```text
runpod_smoke/create_stage1_tiny_dataset.py
runpod_smoke/train_stage1_tiny.sh
```
