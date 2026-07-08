#!/usr/bin/env python3
"""Smoke test HyLaR Stage 2 RL dataset loading and collation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl_dir", default="/workspace/HyLar/RL")
    parser.add_argument("--model_id", default="TencentBAC/HyLaR-Qwen2.5-VL-7B")
    parser.add_argument("--data_path", default="/workspace/data/hylar_rl_tiny/train.parquet")
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rl_dir = Path(args.rl_dir)
    sys.path.insert(0, str(rl_dir))

    from torch.utils.data import DataLoader
    from verl.utils.dataset import RLHFDataset, collate_fn
    from verl.utils.tokenizer import get_processor, get_tokenizer

    tokenizer = get_tokenizer(args.model_id, trust_remote_code=True, use_fast=True)
    processor = get_processor(args.model_id, trust_remote_code=True, use_fast=True)

    dataset = RLHFDataset(
        data_path=args.data_path,
        tokenizer=tokenizer,
        processor=processor,
        prompt_key="problem",
        answer_key="answer",
        image_key="images",
        max_prompt_length=args.max_prompt_length,
        truncation="right",
        format_prompt=str(rl_dir / "examples/format_prompt/hylar_format.jinja"),
        min_pixels=100352,
        max_pixels=802816,
        filter_overlong_and_invalid_prompts=False,
    )

    print("dataset len:", len(dataset))
    item = dataset[0]
    print("item keys:", sorted(item.keys()))
    print("input_ids:", tuple(item["input_ids"].shape))
    print("attention_mask:", tuple(item["attention_mask"].shape))
    print("position_ids:", tuple(item["position_ids"].shape))
    print("ground_truth:", item["ground_truth"])
    print("prompt_before_processor:", item["prompt_before_processor"][:300].replace("\n", "\\n"))
    print("multi_modal_inputs keys:", sorted(item.get("multi_modal_inputs", {}).keys()))

    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
    batch = next(iter(loader))
    print("batch input_ids:", tuple(batch["input_ids"].shape))
    print("batch ground_truth:", batch["ground_truth"].tolist())
    print("Stage 2 dataset smoke OK")


if __name__ == "__main__":
    main()
