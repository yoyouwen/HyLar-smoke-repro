#!/usr/bin/env python3
"""Create a tiny RL parquet dataset for HyLaR Stage 2 smoke tests.

HyLaR's RL loader expects rows with:

- question
- solution
- images

The loader converts them internally to:

- problem = "<image>" + question
- answer = solution
- images = [decoded PIL image]

`images` should be a list with exactly one base64 image string for this smoke.
"""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        default="/workspace/data/hylar_rl_tiny",
        help="Directory where train.parquet and val.parquet will be written.",
    )
    parser.add_argument("--num_rows", type=int, default=2)
    return parser.parse_args()


def make_image_b64(color: str) -> str:
    img = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([64, 64, 192, 192], fill=color)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_rows(num_rows: int) -> list[dict[str, object]]:
    rows = []
    for i in range(num_rows):
        rows.append(
            {
                "question": "What color is the large square in the image? Answer with one word.",
                "solution": "RED",
                "images": [make_image_b64("red")],
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.DataFrame(make_rows(args.num_rows))
    val = pd.DataFrame(make_rows(max(1, min(args.num_rows, 2))))

    train_path = output_dir / "train.parquet"
    val_path = output_dir / "val.parquet"
    train.to_parquet(train_path, index=False)
    val.to_parquet(val_path, index=False)

    print(f"Wrote train rows: {len(train)} -> {train_path}")
    print(f"Wrote val rows: {len(val)} -> {val_path}")
    print(train[["question", "solution"]].head())


if __name__ == "__main__":
    main()
