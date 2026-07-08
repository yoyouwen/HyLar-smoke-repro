#!/usr/bin/env python3
"""Create a tiny Stage 1 dataset compatible with HyLaR's SFT loader.

The Stage 1 loader expects a root directory containing one or more subfolders.
Each subfolder is passed to `datasets.load_dataset(subdir_path, split="train")`.

This script creates:

    /workspace/data/hylar_stage1_tiny/smoke/train.parquet

with Zebra-CoT-like columns:

- Question
- Text Reasoning Trace
- Final Answer
- problem_image_0
- reasoning_image_0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage
from PIL import ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_root",
        default="/workspace/data/hylar_stage1_tiny",
        help="Dataset root passed to --data_path. A smoke/train.parquet file is created under it.",
    )
    parser.add_argument("--num_rows", type=int, default=2)
    return parser.parse_args()


def make_image(path: Path, color: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = PILImage.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([64, 64, 192, 192], fill=color)
    img.save(path)
    return str(path)


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    subdir = root / "smoke"
    image_dir = subdir / "images"
    subdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(args.num_rows):
        problem_path = make_image(image_dir / f"problem_{i}.png", "red")
        reasoning_path = make_image(image_dir / f"reasoning_{i}.png", "red")
        rows.append(
            {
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
                "problem_image_0": problem_path,
                "reasoning_image_0": reasoning_path,
            }
        )

    features = Features(
        {
            "Question": Value("string"),
            "Text Reasoning Trace": Value("string"),
            "Final Answer": Value("string"),
            "problem_image_0": Image(decode=True),
            "reasoning_image_0": Image(decode=True),
        }
    )
    dataset = Dataset.from_list(rows, features=features)
    output = subdir / "train.parquet"
    dataset.to_parquet(str(output))

    print(f"Wrote {len(dataset)} rows to {output}")
    print(f"Use --data_path {root}")


if __name__ == "__main__":
    main()

