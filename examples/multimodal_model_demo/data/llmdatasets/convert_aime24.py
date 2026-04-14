#!/usr/bin/env python3
"""Download and convert the AIME 2024 dataset to the evaluate_text JSON format."""

import argparse
import json
import re
import sys
from pathlib import Path

from common import ensure_datasets_dependency, ensure_parent, read_arrow_table, save_hf_split_to_arrow


PROMPT_TEMPLATE = (
    "Solve the following AIME competition problem. "
    "Your final answer must be an integer between 0 and 999. "
    "End your response with: Answer: <number>\n\n"
    "Problem: {problem}"
)


def extract_boxed(solution: str) -> str:
    pattern = r"\\boxed\{"
    last_boxed = ""
    for match in re.finditer(pattern, solution):
        start = match.end()
        depth = 1
        index = start
        while index < len(solution) and depth > 0:
            if solution[index] == "{":
                depth += 1
            elif solution[index] == "}":
                depth -= 1
            index += 1
        if depth == 0:
            last_boxed = solution[start : index - 1].strip()
    return last_boxed


def convert(arrow_path: Path, output_path: Path) -> None:
    table = read_arrow_table(arrow_path)

    samples = []
    skipped = 0
    for index in range(len(table)):
        problem = table["problem"][index].as_py()
        solution = table["solution"][index].as_py()

        target = extract_boxed(solution)
        if not target:
            print(f"  [warn] row {index}: could not extract boxed answer, skipping")
            skipped += 1
            continue

        prompt = PROMPT_TEMPLATE.format(problem=problem)
        samples.append({"input": prompt, "target": target})

    ensure_parent(output_path)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"Converted {len(samples)} samples ({skipped} skipped) -> {output_path}")


def download_dataset(script_dir: Path, split: str = "test") -> Path:
    load_dataset = ensure_datasets_dependency()
    dataset_dict = load_dataset("math-ai/aime24")
    if split in dataset_dict:
        dataset = dataset_dict[split]
        save_split = split
    else:
        available_splits = list(dataset_dict.keys())
        if len(available_splits) != 1:
            raise ValueError(
                f"Requested split {split!r} is not available. Existing splits: {available_splits}"
            )
        fallback_split = available_splits[0]
        dataset = dataset_dict[fallback_split]
        save_split = split
        print(
            f"[warn] Requested split {split!r} not found, using source split "
            f"{fallback_split!r} and saving it under {save_split!r}."
        )

    arrow_path = script_dir / "aime24" / save_split / "data-00000-of-00001.arrow"
    save_hf_split_to_arrow(dataset, arrow_path)
    print(f"Saved AIME24 {save_split} split -> {arrow_path}")
    return arrow_path


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Download and convert AIME 2024 to evaluate_text JSON format"
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Local split directory name to use when downloading (default: test)",
    )
    parser.add_argument(
        "--arrow",
        default=None,
        help="Path to the Arrow file (default: ./aime24/test/data-00000-of-00001.arrow)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path (default: ../aime24_eval.json)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the dataset to the default local Arrow path before converting",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download the dataset and exit without converting",
    )
    args = parser.parse_args()

    arrow_path = (
        Path(args.arrow)
        if args.arrow
        else script_dir / "aime24" / args.split / "data-00000-of-00001.arrow"
    )
    output_path = Path(args.output) if args.output else data_dir / "aime24_eval.json"

    if args.download or args.download_only:
        arrow_path = download_dataset(script_dir, args.split)
    if args.download_only:
        return

    convert(arrow_path, output_path)


if __name__ == "__main__":
    main()
