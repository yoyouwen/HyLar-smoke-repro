# HyLaR RunPod Smoke Notes

This directory records the lightweight reproduction flow we used before doing
full Stage 1 training. It is meant to be copied or retyped on a RunPod machine.

See `eval_smoke_report.md` and `stage1_smoke_report.md` for completed smoke
results and the exact issues/fixes observed on RunPod.

## Current Pod Target

Smoke/eval pod:

```text
GPU: 1x A100 SXM 80GB
vCPU: 16
RAM: 250GB
Container disk: 80GB
Workspace/volume: mounted at /workspace
Template: Runpod Pytorch 2.8.0
Python: 3.12
Torch: 2.8.0+cu128
CUDA runtime: 12.8
```

This is enough for:

- official checkpoint eval smoke
- Stage 1 import/data/forward debugging
- tiny Stage 1 runs

It is not intended as a full Stage 1 reproduction machine.

## First Checks

Run after the pod starts:

```bash
nvidia-smi
df -h
```

Expected:

- one `NVIDIA A100-SXM4-80GB`
- container disk around `80G`
- `/workspace` mounted with plenty of space

## Directory Layout

```bash
cd /workspace
mkdir -p hf_cache data benchmark outputs

export HF_HOME=/workspace/hf_cache
export TRANSFORMERS_CACHE=/workspace/hf_cache
export HF_DATASETS_CACHE=/workspace/hf_cache/datasets
export XDG_CACHE_HOME=/workspace/.cache
```

Clone the repo:

```bash
cd /workspace
git clone https://github.com/EthenCheng/HyLar.git
cd HyLar
```

## Dependency Setup

Install eval basics:

```bash
pip install -U pip
pip install "transformers==4.51.3" accelerate datasets pandas pillow qwen-vl-utils einops peft pyarrow
```

Install FlashAttention. On RunPod, avoid putting the pip cache on `/workspace`
for this package, otherwise pip may hit an `Invalid cross-device link` error.

```bash
mkdir -p /tmp/pip_cache /tmp/pip_tmp
export PIP_CACHE_DIR=/tmp/pip_cache
export TMPDIR=/tmp/pip_tmp

pip install flash-attn --no-build-isolation --no-cache-dir
```

Check:

```bash
python - <<'PY'
import flash_attn
print("flash-attn ok", flash_attn.__version__)
PY
```

## Import Checks

```bash
python - <<'PY'
import torch
import transformers
import pandas
from PIL import Image
import qwen_vl_utils
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("cuda ok", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0))
print("imports ok")
PY
```

Repo import check:

```bash
cd /workspace/HyLar
export PYTHONPATH=$(pwd)/SFT

python - <<'PY'
from src.model.canvas import Canvas
from src.train.monkey_patch_forward_canvas import replace_qwen2_5_with_canvas_forward
from src.constants import CANVAS_TOKEN, CANVAS_START_TOKEN, CANVAS_END_TOKEN
print(CANVAS_TOKEN, CANVAS_START_TOKEN, CANVAS_END_TOKEN)
print("HyLaR imports ok")
PY
```

## Eval Smoke

Create one synthetic image QA row:

```bash
python runpod_smoke/create_eval_smoke_dataset.py \
  --output /workspace/benchmark/smoke/smoke.parquet
```

Run official checkpoint eval on the one-row dataset:

```bash
export HF_HOME=/workspace/hf_cache
export TRANSFORMERS_CACHE=/workspace/hf_cache
export HF_DATASETS_CACHE=/workspace/hf_cache/datasets
export PYTHONPATH=$(pwd)/SFT

python Evaluate/eval_HyLar.py \
  --model_path TencentBAC/HyLaR-Qwen2.5-VL-7B \
  --data_path /workspace/benchmark/smoke/smoke.parquet \
  --output_path /workspace/outputs/eval_smoke \
  --num_gpus 1 \
  --num_samples 1 \
  --max_new_tokens 256 \
  --max_latent_steps 32
```

If the model path fails, check the latest official checkpoint name from the
repo README/HuggingFace page.

Known issue: Runpod Pytorch 2.8.0 may ship with `transformers 5.x`. That version
can rename Qwen2.5-VL internals from `model.*` to `model.language_model.*`,
which causes a large MISSING/UNEXPECTED load report for the official HyLaR
checkpoint. Pin Transformers to a 4.x release before running eval:

```bash
pip install --force-reinstall --no-deps "transformers==4.51.3"
```

Another known issue: newer processors may return `mm_token_type_ids`, which the
HyLaR patched forward does not accept. The local smoke patch removes that key
from eval inputs.

## Small-Set Benchmark Metric

After the synthetic eval smoke passes, run a real benchmark subset to get a
preliminary metric. Put benchmark parquet files under `/workspace/benchmark`
using the paths expected by `Evaluate/eval_HyLar.py`, for example:

```text
/workspace/benchmark/V_star/val.parquet
/workspace/benchmark/MMStar/mmstar_val.parquet
/workspace/benchmark/MMVP/MMVP_dataset.parquet
/workspace/benchmark/HRBench/hr_bench_4k_val.parquet
```

Then run:

```bash
cd /workspace/HyLar-smoke-repro

export DATASET_NAME=V_star
export NUM_SAMPLES=100
export NUM_GPUS=2

bash runpod_smoke/run_eval_subset_metric.sh
```

This writes:

```text
/workspace/outputs/metric_subset/V_star_n100/eval_results.json
/workspace/outputs/metric_subset/V_star_n100/eval_exact_score.json
```

The local exact score is a quick preliminary number. For a more faithful
semantic score, run the official LLM-as-judge script:

```bash
export OPENAI_API_KEY="..."
python Evaluate/Accuracy_judge.py \
  --input_path /workspace/outputs/metric_subset/V_star_n100/eval_results.json \
  --output_path /workspace/outputs/metric_subset/V_star_n100/eval_judged.json \
  --concurrency 2
```

## Stage 1 Smoke Direction

After eval smoke succeeds, test Stage 1 with tiny settings on the same pod:

```bash
NUM_DEVICES=1
BATCH_PER_DEVICE=1
GLOBAL_BATCH_SIZE=8
GRAD_ACCUM_STEPS=8
MAX_TOKEN=1024
CANVAS_TOKEN_NUM=16
```

For a 7B smoke run, keep `MAX_TOKEN` small. If it OOMs, use Qwen2.5-VL-3B for
debugging or reduce `CANVAS_TOKEN_NUM` to 8.

Success criteria for Stage 1 smoke:

- base Qwen2.5-VL loads
- SigLIP2 canvas encoder loads
- one batch is built
- `canvas_embedding.shape`, `outputs.hidden_states.shape`, and
  `outputs.inputs_embeds.shape` print correctly
- CE loss and canvas loss are finite
- one backward pass and one Trainer optimizer step complete
- final full-model save can be skipped for smoke runs to avoid writing the full
  7B model

### Stage 1 Collator Smoke

This downloads only processors and checks synthetic Zebra-CoT style preprocessing.

```bash
cd /workspace/HyLar
export PYTHONPATH=$(pwd)/SFT

python runpod_smoke/stage1_collator_smoke.py \
  --model_id Qwen/Qwen2.5-VL-7B-Instruct \
  --canvas_encoder google/siglip2-so400m-patch14-384 \
  --canvas_token_num 16 \
  --max_tokens 1024
```

### Stage 1 Forward/Loss Smoke

This loads Qwen2.5-VL plus SigLIP2 and computes one CE + canvas loss. Default is
forward-only.

```bash
cd /workspace/HyLar
export PYTHONPATH=$(pwd)/SFT

python runpod_smoke/stage1_forward_smoke.py \
  --model_id Qwen/Qwen2.5-VL-7B-Instruct \
  --canvas_encoder google/siglip2-so400m-patch14-384 \
  --canvas_token_num 16 \
  --max_tokens 1024 \
  --attn flash_attention_2
```

If this OOMs on a single A100, retry with `--attn sdpa`, lower
`--canvas_token_num 8`, or use `Qwen/Qwen2.5-VL-3B-Instruct`.

### Stage 1 Trainer Entrypoint Smoke

After forward/backward smoke succeeds, create a tiny local SFT dataset and run
`train_canvas.py` for one Trainer step. This freezes the LLM to avoid creating
full 7B Adam optimizer states on a single GPU.

```bash
cd /workspace/HyLar
bash runpod_smoke/train_stage1_tiny.sh
```

This is not a real reproduction setting. It is only intended to verify:

- local `datasets.load_dataset` layout
- `train_canvas.py` argument parsing
- `CanvasSFTTrainer.compute_loss`
- optimizer/trainer step
- train path before final full-model serialization

The script sets:

```bash
export HYLAR_SKIP_FINAL_SAVE=1
```

This avoids saving the full 7B base model during smoke testing. In the observed
RunPod run, training completed successfully but full safetensors serialization
hit disk quota. For real Stage 1 reproduction, either save only trainable canvas
weights or provision enough checkpoint storage.
