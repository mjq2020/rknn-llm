#!/usr/bin/env python3
"""Download and convert the MATH-500 dataset to the evaluate_text JSON format."""

import argparse
import json
import sys
from pathlib import Path

from common import ensure_datasets_dependency, ensure_parent, read_arrow_table, save_hf_split_to_arrow


PROMPT_TEMPLATE = (
    "Solve the following math problem. "
    "End your response with: Answer: <answer>\n\n"
    "Problem: {problem}"
)

PROMPT_TEMPLATE_WITH_SUBJECT = (
    "Solve the following {subject} problem (difficulty level {level}/5). "
    "End your response with: Answer: <answer>\n\n"
    "Problem: {problem}"
)


def convert(
    arrow_path: Path,
    output_path: Path,
    subject_filter: str | None = None,
    level_filter: int | None = None,
    include_subject: bool = False,
) -> None:
    table = read_arrow_table(arrow_path)

    samples = []
    skipped = 0
    for index in range(len(table)):
        problem = table["problem"][index].as_py()
        answer = table["answer"][index].as_py()
        subject = table["subject"][index].as_py()
        level = table["level"][index].as_py()

        if subject_filter and subject.lower() != subject_filter.lower():
            skipped += 1
            continue
        if level_filter is not None and level != level_filter:
            skipped += 1
            continue
        if not answer:
            print(f"  [warn] row {index}: empty answer field, skipping")
            skipped += 1
            continue

        if include_subject:
            prompt = PROMPT_TEMPLATE_WITH_SUBJECT.format(
                problem=problem, subject=subject, level=level
            )
        else:
            prompt = PROMPT_TEMPLATE.format(problem=problem)

        samples.append({"input": prompt, "target": answer})

    ensure_parent(output_path)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    filter_desc = []
    if subject_filter:
        filter_desc.append(f"subject={subject_filter}")
    if level_filter is not None:
        filter_desc.append(f"level={level_filter}")
    filter_text = f" (filters: {', '.join(filter_desc)})" if filter_desc else ""
    print(f"Converted {len(samples)} samples ({skipped} skipped){filter_text} -> {output_path}")


def download_dataset(script_dir: Path, split: str = "test") -> Path:
    load_dataset = ensure_datasets_dependency()
    dataset_dict = load_dataset("HuggingFaceH4/MATH-500")
    if split not in dataset_dict:
        raise ValueError(
            f"Requested split {split!r} is not available. Existing splits: {list(dataset_dict.keys())}"
        )
    arrow_path = script_dir / "MATH-500" / split / "data-00000-of-00001.arrow"
    save_hf_split_to_arrow(dataset_dict[split], arrow_path)
    print(f"Saved MATH-500 {split} split -> {arrow_path}")
    return arrow_path


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Download and convert MATH-500 to evaluate_text JSON format"
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split to convert/download (default: test)",
    )
    parser.add_argument(
        "--arrow",
        default=None,
        help="Path to the Arrow file (default: ./MATH-500/test/data-00000-of-00001.arrow)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path (default: ../math500_eval.json)",
    )
    parser.add_argument(
        "--subject",
        default=None,
        help=(
            "Filter by subject (case-insensitive). Available subjects: "
            "Algebra, Counting & Probability, Geometry, Intermediate Algebra, "
            "Number Theory, Prealgebra, Precalculus"
        ),
    )
    parser.add_argument(
        "--level",
        type=int,
        default=None,
        choices=[1, 2, 3, 4, 5],
        help="Filter by difficulty level (1=easiest, 5=hardest)",
    )
    parser.add_argument(
        "--include-subject",
        action="store_true",
        help="Include subject and level info in the prompt",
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
        else script_dir / "MATH-500" / args.split / "data-00000-of-00001.arrow"
    )
    output_path = Path(args.output) if args.output else data_dir / "math500_eval.json"

    if args.download or args.download_only:
        arrow_path = download_dataset(script_dir, args.split)
    if args.download_only:
        return

    convert(
        arrow_path,
        output_path,
        subject_filter=args.subject,
        level_filter=args.level,
        include_subject=args.include_subject,
    )


if __name__ == "__main__":
    main()
