#!/usr/bin/env python3
"""Download and convert the GSM8K dataset to the evaluate_text JSON format."""

import argparse
import json
import re
import sys
from pathlib import Path

from common import ensure_datasets_dependency, ensure_parent, read_arrow_table, save_hf_split_to_arrow


PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "End your response with: Answer: <number>\n\n"
    "Question: {question}"
)


def extract_final_answer(answer: str) -> str:
    match = re.search(r"####\s*(.+)", answer)
    if match:
        return match.group(1).strip().replace(",", "")
    return ""


def convert(arrow_path: Path, output_path: Path) -> None:
    table = read_arrow_table(arrow_path)

    samples = []
    skipped = 0
    for index in range(len(table)):
        question = table["question"][index].as_py()
        answer_raw = table["answer"][index].as_py()

        target = extract_final_answer(answer_raw)
        if not target:
            print(f"  [warn] row {index}: could not extract '#### ' answer, skipping")
            skipped += 1
            continue

        prompt = PROMPT_TEMPLATE.format(question=question)
        samples.append({"input": prompt, "target": target})

    ensure_parent(output_path)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"Converted {len(samples)} samples ({skipped} skipped) -> {output_path}")


def download_dataset(script_dir: Path, split: str) -> Path:
    load_dataset = ensure_datasets_dependency()
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    arrow_path = script_dir / "gsm8k" / split / "data-00000-of-00001.arrow"
    save_hf_split_to_arrow(dataset, arrow_path)
    print(f"Saved GSM8K {split} split -> {arrow_path}")
    return arrow_path


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Download and convert GSM8K to evaluate_text JSON format"
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="test",
        help="Dataset split to convert (default: test)",
    )
    parser.add_argument(
        "--arrow",
        default=None,
        help="Path to the Arrow file (overrides --split)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path (default: ../gsm8k_<split>_eval.json)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the requested split to the default local Arrow path before converting",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download the requested split and exit without converting",
    )
    args = parser.parse_args()

    arrow_path = (
        Path(args.arrow)
        if args.arrow
        else script_dir / "gsm8k" / args.split / "data-00000-of-00001.arrow"
    )
    output_path = (
        Path(args.output)
        if args.output
        else data_dir / f"gsm8k_{args.split}_eval.json"
    )

    if args.download or args.download_only:
        arrow_path = download_dataset(script_dir, args.split)
    if args.download_only:
        return

    convert(arrow_path, output_path)


if __name__ == "__main__":
    main()
