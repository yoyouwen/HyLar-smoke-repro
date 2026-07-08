#!/usr/bin/env python3
"""Stage 1 forward/loss smoke test.

This loads Qwen2.5-VL plus the SigLIP2 canvas extractor, builds one synthetic
Stage 1 batch, and computes CE + canvas loss with HyLaR's patched forward.

Default mode is forward-only to avoid single-GPU OOM. Pass --backward to test a
single backward pass.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import torch
from PIL import Image, ImageDraw
from transformers import AutoConfig, AutoProcessor, SiglipImageProcessor


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SFT_ROOT = os.path.join(REPO_ROOT, "SFT")
if SFT_ROOT not in sys.path:
    sys.path.insert(0, SFT_ROOT)

from src.dataset.canvas_sft_dataset import CanvasDataCollator  # noqa: E402
from src.model.canvas import Canvas  # noqa: E402
from src.model.canvas_extractor import CanvasExtractor_Siglip  # noqa: E402
from src.train.monkey_patch_forward_canvas import replace_qwen2_5_with_canvas_forward  # noqa: E402


@dataclass
class SmokeArgs:
    image_max_pixels: int
    pattern: str
    canvas_token_num: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--canvas_encoder", default="google/siglip2-so400m-patch14-384")
    parser.add_argument("--canvas_token_num", type=int, default=16)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--canvas_lambda", type=float, default=0.5)
    parser.add_argument("--attn", default="flash_attention_2", choices=["flash_attention_2", "sdpa"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backward", action="store_true")
    return parser.parse_args()


def make_image(color: str) -> Image.Image:
    img = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([64, 64, 192, 192], fill=color)
    return img


def make_sample() -> dict:
    return {
        "Question": (
            "<image_start>[problem_image_0]<image_end>\n"
            "What color is the large square in the image?"
        ),
        "Text Reasoning Trace": (
            "THOUGHT 1: I should inspect the central object carefully. "
            "<image_start>[reasoning_image_0]<image_end> "
            "THOUGHT 2: The central square is clearly red."
        ),
        "Final Answer": "RED",
        "problem_image_0": make_image("red"),
        "reasoning_image_0": make_image("red"),
    }


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.bfloat16

    replace_qwen2_5_with_canvas_forward()

    config = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    model = Canvas.from_pretrained(
        args.model_id,
        config=config,
        torch_dtype=dtype,
        attn_implementation=args.attn,
    ).to(device)
    model.config.use_cache = False

    processor = AutoProcessor.from_pretrained(
        args.model_id,
        min_pixels=128 * 28 * 28,
        max_pixels=args.max_tokens * 28 * 28,
        trust_remote_code=True,
    )
    processor.tokenizer.add_tokens(
        ["<|canvas|>", "<|canvas_start|>", "<|canvas_end|>"],
        special_tokens=False,
    )

    canvas_id = processor.tokenizer.convert_tokens_to_ids("<|canvas|>")
    canvas_start_id = processor.tokenizer.convert_tokens_to_ids("<|canvas_start|>")
    canvas_end_id = processor.tokenizer.convert_tokens_to_ids("<|canvas_end|>")

    model.config.canvas_id = canvas_id
    model.config.canvas_start_id = canvas_start_id
    model.config.canvas_end_id = canvas_end_id
    model.config.canvas_token_num = args.canvas_token_num
    model.config.compress_strategy = "compressor"
    if model.config.vocab_size < len(processor.tokenizer):
        model.resize_token_embeddings(len(processor.tokenizer))

    canvas_processor = SiglipImageProcessor.from_pretrained(args.canvas_encoder)
    canvas_config = AutoConfig.from_pretrained(args.canvas_encoder, trust_remote_code=True)
    canvas_extractor = CanvasExtractor_Siglip(
        args.canvas_encoder,
        canvas_token_num=args.canvas_token_num,
        llm_hidden_dim=model.config.hidden_size,
        config=canvas_config,
        torch_dtype=dtype,
        attn_implementation=args.attn,
        use_compressor=True,
        compressor_n_heads=8,
        compressor_n_layers=2,
    ).to(device)
    model.canvas_extractor = canvas_extractor

    collator = CanvasDataCollator(
        processor=processor,
        canvas_processor=canvas_processor,
        args=SmokeArgs(
            image_max_pixels=args.max_tokens * 28 * 28,
            pattern="vl",
            canvas_token_num=args.canvas_token_num,
        ),
    )
    batch = move_batch_to_device(collator([make_sample()]), device)

    canvas_pixels = batch.pop("canvas_pixel_values")
    canvas_embedding = model.canvas_extractor(canvas_pixels)
    batch["canvas_embedding"] = canvas_embedding

    model.train(args.backward)
    with torch.set_grad_enabled(args.backward):
        outputs = model(**batch, return_dict=True)
        ce_loss = outputs.loss
        predict_embeddings = outputs.hidden_states
        canvas_image_mask = batch["canvas_image_mask"]
        shift_image_mask = canvas_image_mask[:, -(predict_embeddings.shape[1] - 1) :].to(device)
        shift_predict_embeddings = predict_embeddings[..., :-1, :][shift_image_mask != 0].contiguous()
        input_embeddings = outputs.inputs_embeds
        gt_embeddings = input_embeddings[..., 1:, :][shift_image_mask != 0].contiguous()
        canvas_loss = torch.nn.functional.mse_loss(shift_predict_embeddings, gt_embeddings)
        total_loss = ce_loss + args.canvas_lambda * canvas_loss
        if args.backward:
            total_loss.backward()

    print("Stage 1 forward smoke OK")
    print("input_ids:", tuple(batch["input_ids"].shape))
    print("canvas_embedding:", tuple(canvas_embedding.shape))
    print("outputs.hidden_states:", tuple(predict_embeddings.shape))
    print("outputs.inputs_embeds:", tuple(input_embeddings.shape))
    print("canvas positions:", int((batch["input_ids"] == canvas_id).sum().item()))
    print("canvas_image_mask:", int(canvas_image_mask.sum().item()))
    print("ce_loss:", float(ce_loss.detach().cpu()))
    print("canvas_loss:", float(canvas_loss.detach().cpu()))
    print("total_loss:", float(total_loss.detach().cpu()))
    if args.backward:
        print("backward: ok")


if __name__ == "__main__":
    main()
