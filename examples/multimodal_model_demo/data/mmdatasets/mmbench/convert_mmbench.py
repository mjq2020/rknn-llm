#!/usr/bin/env python3
"""Download and convert MMBench to the evaluate multimodal JSON format."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def build_prompt(entry: dict) -> str:
    parts = []

    hint = entry.get("hint") or ""
    if hint:
        parts.append(hint)

    parts.append(entry["question"])

    for letter in ("A", "B", "C", "D"):
        value = entry.get(letter)
        if value is not None and value != "":
            parts.append(f"{letter}. {value}")

    parts.append("Answer with a single letter only.")

    return "\n".join(parts)


def save_jsonl(records: list[dict], output_path: Path) -> None:
    ensure_parent(output_path)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False))
            f.write("\n")


def convert(
    input_path: Path,
    output_path: Path,
    img_dir: Path,
    max_samples: int = 0,
    entry_split_filter: str | None = None,
) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    ensure_parent(output_path)

    samples = []
    skipped = 0

    with input_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[warn] line {lineno}: JSON parse error - {exc}")
                skipped += 1
                continue

            if entry_split_filter and entry.get("split") != entry_split_filter:
                continue

            index = entry.get("index", lineno)
            answer = (entry.get("answer") or "").strip()
            image_b64 = entry.get("image") or ""

            if not answer:
                print(f"[warn] line {lineno}: missing answer, skipping")
                skipped += 1
                continue

            image_name = f"{index}.jpg"
            image_path = img_dir / image_name

            if image_b64:
                try:
                    image_data = base64.b64decode(image_b64)
                    with image_path.open("wb") as img_f:
                        img_f.write(image_data)
                except Exception as exc:  # pragma: no cover - defensive
                    print(f"[warn] line {lineno}: image decode failed - {exc}")
                    skipped += 1
                    continue

            sample = {
                "image": image_name,
                "input": build_prompt(entry),
                "target": answer.upper(),
            }
            samples.append(sample)

            if max_samples and len(samples) >= max_samples:
                break

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"Converted {len(samples)} samples (skipped {skipped})")
    print(f"Dataset: {output_path}")
    print(f"Images : {img_dir}")


def download_dataset(split: str, output_path: Path, max_samples: int = 0) -> Path:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required for downloading. Run: pip install datasets"
        ) from exc

    dataset = load_dataset("HuggingFaceM4/MMBench", split=split)
    records = []
    for index, row in enumerate(dataset):
        records.append(dict(row))
        if max_samples and index + 1 >= max_samples:
            break

    save_jsonl(records, output_path)
    print(f"Saved MMBench {split} split -> {output_path}")
    return output_path


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir.parents[1]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-i",
        "--input",
        default=None,
        help="MMBench JSONL input file (default: ./mmbench_<split>.jsonl)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output datasets JSON file (default: ../../mmbench_<split>_eval.json)",
    )
    parser.add_argument(
        "-d",
        "--imgdir",
        default=None,
        help="Directory to save decoded images (default: ./images/<split>)",
    )
    parser.add_argument(
        "-n",
        "--num",
        type=int,
        default=0,
        help="Max samples to download/convert (0 = all)",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["validation", "test"],
        help="HuggingFace split to download (default: validation)",
    )
    parser.add_argument(
        "--entry-split",
        default=None,
        help="Optional filter for the JSONL field 'split' (for example: dev)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the split to a local JSONL file before converting",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download the split to a local JSONL file and exit without converting",
    )
    args = parser.parse_args()

    input_path = (
        Path(args.input)
        if args.input
        else script_dir / f"mmbench_{args.split}.jsonl"
    )
    output_path = (
        Path(args.output)
        if args.output
        else data_dir / f"mmbench_{args.split}_eval.json"
    )
    img_dir = (
        Path(args.imgdir)
        if args.imgdir
        else script_dir / "images" / args.split
    )

    if args.download or args.download_only:
        input_path = download_dataset(args.split, input_path, args.num)
    if args.download_only:
        return

    convert(
        input_path=input_path,
        output_path=output_path,
        img_dir=img_dir,
        max_samples=args.num,
        entry_split_filter=args.entry_split,
    )


if __name__ == "__main__":
    main()
