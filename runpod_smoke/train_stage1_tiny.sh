#!/usr/bin/env bash
set -euo pipefail

# Run from /workspace/HyLar on the RunPod machine.
# This is a Trainer-entrypoint smoke, not a real Stage 1 reproduction run.

export HF_HOME=${HF_HOME:-/workspace/hf_cache}
unset TRANSFORMERS_CACHE || true
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/workspace/hf_cache/datasets}
export PYTHONPATH=$(pwd)/SFT
export WANDB_DISABLED=true
export HYLAR_SKIP_FINAL_SAVE=1

MODEL_NAME=${MODEL_NAME:-Qwen/Qwen2.5-VL-7B-Instruct}
CANVAS_ENCODER=${CANVAS_ENCODER:-google/siglip2-so400m-patch14-384}
DATA_PATH=${DATA_PATH:-/workspace/data/hylar_stage1_tiny}
OUTPUT_DIR=${OUTPUT_DIR:-/workspace/outputs/stage1_trainer_smoke}

python runpod_smoke/create_stage1_tiny_dataset.py --output_root "$DATA_PATH" --num_rows 2

cd SFT

python src/train/train_canvas.py \
  --run_name stage1_trainer_smoke \
  --pattern vl \
  --model_id "$MODEL_NAME" \
  --canvas_encoder "$CANVAS_ENCODER" \
  --data_path "$DATA_PATH" \
  --remove_unused_columns False \
  --freeze_vision_tower True \
  --freeze_merger True \
  --freeze_llm True \
  --max_grad_norm 1.0 \
  --learning_rate 1e-5 \
  --canvas_lr 1e-4 \
  --canvas_loss mse \
  --canvas_lambda 0.5 \
  --use_canvas_compressor True \
  --compressor_n_heads 8 \
  --compressor_n_layers 2 \
  --canvas_token_num 16 \
  --bf16 True \
  --fp16 False \
  --disable_flash_attn2 False \
  --output_dir "$OUTPUT_DIR" \
  --num_train_epochs 1 \
  --max_steps 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --image_min_pixels $((128 * 28 * 28)) \
  --image_max_pixels $((1024 * 28 * 28)) \
  --weight_decay 0.1 \
  --warmup_ratio 0.0 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --tf32 False \
  --gradient_checkpointing False \
  --save_strategy no \
  --dataloader_num_workers 0 \
  --random_seed 42 \
  --report_to none
