#!/usr/bin/env python3
"""Smoke test HyLaR Stage 2 reward functions without vLLM or Ray."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rl_dir",
        default="/workspace/HyLar/RL",
        help="Path to the RL directory on RunPod.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rl_dir = Path(args.rl_dir)
    sys.path.insert(0, str(rl_dir))

    # The reward file only needs rollout.utils.util, but importing it normally
    # executes rollout/__init__.py, which pulls in vLLM. Keep this smoke light.
    rollout_dir = rl_dir / "verl/workers/rollout"
    utils_dir = rollout_dir / "utils"
    rollout_pkg = types.ModuleType("verl.workers.rollout")
    rollout_pkg.__path__ = [str(rollout_dir)]
    utils_pkg = types.ModuleType("verl.workers.rollout.utils")
    utils_pkg.__path__ = [str(utils_dir)]
    sys.modules.setdefault("verl.workers.rollout", rollout_pkg)
    sys.modules.setdefault("verl.workers.rollout.utils", utils_pkg)

    util_name = "verl.workers.rollout.utils.util"
    if util_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(util_name, utils_dir / "util.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load rollout utils util.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[util_name] = module
        spec.loader.exec_module(module)

    from examples.reward_function.hylar_reward_function import (
        compute_score,
        compute_score_w_prev_correctness,
        format_reward,
    )

    good = (
        "<think>I should inspect the image.</think>"
        "<|canvas_start|><canvas><|canvas_end|>"
        "<think>The square is red.</think>"
        "<answer>RED</answer>"
    )
    bad_format = "<think>The square is red.</think><answer>RED</answer>"

    print("format good:", format_reward(good))
    print("format bad:", format_reward(bad_format))

    scores = compute_score(
        [good, bad_format],
        ["RED", "RED"],
        resp_lengths=torch.tensor([32, 16]),
        ref_resp_lengths=torch.tensor([0, 0]),
    )
    print("compute_score:", scores)

    scores_prev = compute_score_w_prev_correctness(
        [good, bad_format],
        [1.0, 0.0],
        resp_lengths=torch.tensor([32, 16]),
        ref_resp_lengths=torch.tensor([0, 0]),
    )
    print("compute_score_w_prev_correctness:", scores_prev)

    assert scores[0]["format"] == 1.0
    assert scores[0]["accuracy"] == 1.0
    assert scores_prev[0]["overall"] > scores_prev[1]["overall"]
    print("Stage 2 reward smoke OK")


if __name__ == "__main__":
    main()
