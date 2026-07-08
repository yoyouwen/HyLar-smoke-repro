#!/usr/bin/env python3
"""Lightweight local scoring for HyLaR eval_results.json.

This is intended for quick small-set metric checks before running the
API-based judge. It is conservative and should be reported as preliminary.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def normalize(text):
    text = str(text or "")
    text = re.sub(r"<\|im_end\|>", " ", text)
    answer_match = re.search(r"<answer>(.*?)</answer>", text, flags=re.I | re.S)
    if answer_match:
        text = answer_match.group(1)
    text = text.strip().lower()
    text = re.sub(r"^(answer|option|the answer is)\s*[:\-]?\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" \t\r\n.,;:!?\"'`()[]{}")
    return text


def first_choice_letter(text):
    norm = normalize(text)
    match = re.search(r"\b([a-e])\b", norm)
    if match:
        return match.group(1).upper()
    if len(norm) == 1 and norm in "abcde":
        return norm.upper()
    return None


def is_correct(response, gt_answer):
    pred = normalize(response)
    gt = normalize(gt_answer)
    if not gt:
        return False
    if pred == gt:
        return True

    gt_letter = first_choice_letter(gt)
    pred_letter = first_choice_letter(pred)
    if gt_letter and pred_letter and gt_letter == pred_letter:
        return True

    # Conservative containment rule for short answers. This catches responses
    # like "Red.<|im_end|>" vs "RED" without blessing long unrelated text.
    if len(gt) <= 32 and re.search(rf"\b{re.escape(gt)}\b", pred):
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", default=None)
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path) if args.output_path else input_path.with_name("eval_exact_score.json")

    data = json.loads(input_path.read_text())
    results = data.get("results", [])

    scored = []
    category_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    correct = 0
    total = 0
    for item in results:
        ok = is_correct(item.get("response", ""), item.get("gt_answer", ""))
        total += 1
        correct += int(ok)
        cat = item.get("category", "unknown")
        category_stats[cat]["total"] += 1
        category_stats[cat]["correct"] += int(ok)
        scored.append({**item, "exact_correct": ok})

    category_accuracy = {
        cat: {
            **stats,
            "accuracy": stats["correct"] / stats["total"] if stats["total"] else 0.0,
        }
        for cat, stats in sorted(category_stats.items())
    }
    output = {
        "model_path": data.get("model_path"),
        "data_path": data.get("data_path"),
        "dataset_name": data.get("dataset_name"),
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "scoring_note": "Preliminary local exact/letter/short-answer score; use Accuracy_judge.py for semantic judging.",
        "category_accuracy": category_accuracy,
        "results": scored,
    }
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))

    print(f"total: {total}")
    print(f"correct: {correct}")
    print(f"accuracy: {output['accuracy']:.2%}")
    print(f"wrote: {output_path}")


if __name__ == "__main__":
    main()
