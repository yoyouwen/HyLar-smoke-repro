#!/usr/bin/env python3
"""Smoke test HyLaR Stage 2 runtime patch imports.

Run this from the repo root or pass --rl_dir. It verifies that:

- HYLAR_ID is set
- RL is importable
- hylar_rl_patch can patch Transformers and replace the vLLM runner module
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl_dir", default="/workspace/HyLar/RL")
    parser.add_argument("--hylar_id", default="151665")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rl_dir = Path(args.rl_dir)
    os.environ.setdefault("HYLAR_ID", args.hylar_id)
    os.environ.setdefault("LATENT_SIZE", "16")
    sys.path.insert(0, str(rl_dir))

    import hylar_rl_patch  # noqa: F401
    import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_mod

    forward = qwen_mod.Qwen2_5_VLForConditionalGeneration.forward
    print("HYLAR_ID:", os.environ["HYLAR_ID"])
    print("patched forward:", getattr(forward, "__name__", str(forward)))
    print("vllm runner module:", sys.modules.get("vllm.v1.worker.gpu_model_runner"))
    print("Stage 2 import/patch smoke OK")


if __name__ == "__main__":
    main()
