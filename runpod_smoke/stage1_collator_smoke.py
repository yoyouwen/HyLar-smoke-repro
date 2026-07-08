#!/usr/bin/env python3
"""Stage 1 data-collator smoke test.

This does not load the 7B model. It only verifies that a synthetic Zebra-CoT
style sample can flow through HyLaR's Stage 1 collator and produce the expected
batch keys/shapes.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

from PIL import Image, ImageDraw
from transformers import AutoProcessor, SiglipImageProcessor


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SFT_ROOT = os.path.join(REPO_ROOT, "SFT")
if SFT_ROOT not in sys.path:
    sys.path.insert(0, SFT_ROOT)

from src.dataset.canvas_sft_dataset import CanvasDataCollator  # noqa: E402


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
    parser.add_argument("--pattern", default="vl")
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


def shape_or_type(value):
    if hasattr(value, "shape"):
        return tuple(value.shape)
    return type(value).__name__


def main() -> None:
    args = parse_args()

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

    canvas_processor = SiglipImageProcessor.from_pretrained(args.canvas_encoder)
    collator = CanvasDataCollator(
        processor=processor,
        canvas_processor=canvas_processor,
        args=SmokeArgs(
            image_max_pixels=args.max_tokens * 28 * 28,
            pattern=args.pattern,
            canvas_token_num=args.canvas_token_num,
        ),
    )

    batch = collator([make_sample()])

    print("Stage 1 collator smoke OK")
    for key, value in batch.items():
        print(f"{key}: {shape_or_type(value)}")

    canvas_id = processor.tokenizer.convert_tokens_to_ids("<|canvas|>")
    canvas_count = int((batch["input_ids"] == canvas_id).sum().item())
    mask_count = int(batch.get("canvas_image_mask", 0).sum().item())
    print("canvas_id:", canvas_id)
    print("canvas token count:", canvas_count)
    print("canvas_image_mask count:", mask_count)


if __name__ == "__main__":
    main()
