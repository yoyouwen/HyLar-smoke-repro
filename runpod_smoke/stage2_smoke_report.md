# HyLaR Stage 2 Smoke Plan

Date: 2026-07-07

## Goal

Start Stage 2 / DePO reproduction carefully by validating the smallest pieces
before launching the full Ray + vLLM + FSDP training job.

Stage 2 is more fragile than Stage 1 because it combines:

```text
HyLaR Transformers patch
HyLaR vLLM runner patch
Ray workers
verl PPO trainer
vLLM rollout
reward / rule-based judge
optional API judge
```

## Official Stage 2 Baseline

Official entrypoint:

```bash
cd RL
bash examples/depo_train.sh
```

Important official defaults:

```text
GPUs: 8
Model path: path/to/your/hylar/checkpoint
Rollout n: 8
Rollout batch size: 64
Max prompt length: 8192
Max response length: 2048
Sampling strategy: hylar
Reward: compute_score_w_prev_correctness
Judge: rule_then_api_batch_judge
Judge model: gpt-5
```

The official RL environment is Python 3.11, torch 2.6.0, vLLM 0.8.5, and
flash-attn 2.7.2.post1. Our current RunPod smoke environment is Python 3.12 and
torch 2.8.0, so we should expect possible vLLM compatibility issues.

## Smoke Levels

### Level 1: Import/Patch Smoke

Verifies `hylar_rl_patch` can patch Transformers and vLLM imports.

```bash
cd /workspace/HyLar
export HYLAR_ID=151665
export LATENT_SIZE=16
python runpod_smoke/stage2_import_patch_smoke.py
```

### Level 2: Reward Smoke

Verifies the HyLaR reward functions without Ray, vLLM, or API calls.

```bash
cd /workspace/HyLar
python runpod_smoke/stage2_reward_smoke.py
```

### Level 3: Dataset Smoke

Creates a tiny RL parquet and checks the RL loader/collator.

```bash
cd /workspace/HyLar
python runpod_smoke/create_stage2_rl_tiny_dataset.py \
  --output_dir /workspace/data/hylar_rl_tiny \
  --num_rows 2

python runpod_smoke/stage2_dataset_smoke.py \
  --model_id TencentBAC/HyLaR-Qwen2.5-VL-7B \
  --data_path /workspace/data/hylar_rl_tiny/train.parquet \
  --max_prompt_length 1024
```

Expected dataset schema:

```text
question: string
solution: string
images: list[str], one base64 image per row
```

The RL loader internally maps this to:

```text
problem = "<image>" + question
answer = solution
images = [PIL image]
```

## First Real Training Smoke

Only after the three smoke levels pass, try a 1-GPU/1-step training smoke with:

```text
trainer.n_gpus_per_node=1
trainer.max_steps=1
trainer.val_before_train=false
trainer.logger=["console"]
trainer.save_freq=-1
trainer.save_samples=false
data.rollout_batch_size=1
data.mini_rollout_batch_size=1
data.val_batch_size=1
data.train_max_samples=2
data.val_max_samples=1
data.max_prompt_length=1024
data.max_response_length=256
worker.rollout.n=1
worker.rollout.tensor_parallel_size=1
worker.rollout.gpu_memory_utilization=0.45
worker.rollout.max_num_seqs=1
worker.rollout.max_num_batched_tokens=4096
```

For the first training smoke, avoid API dependency by using the local reward
path if possible. Full reproduction should restore the API judge settings from
`examples/depo_train.sh`.

## Current Status

```text
Stage 2 not run yet.
Prepared smoke scripts:
  - create_stage2_rl_tiny_dataset.py
  - stage2_import_patch_smoke.py
  - stage2_reward_smoke.py
  - stage2_dataset_smoke.py
```
