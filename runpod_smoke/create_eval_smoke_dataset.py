#!/usr/bin/env python3
"""Create a one-row parquet dataset for HyLaR eval smoke testing.

The eval script expects these columns:

- question
- solution
- images

`images` is a base64-encoded image string.
"""

import argparse
import base64
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="/workspace/benchmark/smoke/smoke.parquet",
        help="Output parquet path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([64, 64, 192, 192], fill="red")

    buf = BytesIO()
    img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    df = pd.DataFrame(
        [
            {
                "question": "What color is the large square in the image? Answer with one word.",
                "solution": "RED",
                "images": img_b64,
            }
        ]
    )
    df.to_parquet(output, index=False)
    print(f"Wrote {len(df)} row to {output}")
    print(df[["question", "solution"]])


if __name__ == "__main__":
    main()

