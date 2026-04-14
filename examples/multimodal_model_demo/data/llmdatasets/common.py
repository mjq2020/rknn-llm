#!/usr/bin/env python3
"""Shared helpers for llmdatasets download and conversion scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pyarrow as pa


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_arrow_table(arrow_path: Path) -> pa.Table:
    with pa.memory_map(str(arrow_path), "r") as source:
        reader = pa.ipc.open_stream(source)
        return reader.read_all()


def write_arrow_table(table: pa.Table, output_path: Path) -> None:
    ensure_parent(output_path)
    with pa.OSFile(str(output_path), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table.combine_chunks())


def save_hf_split_to_arrow(dataset_split, output_path: Path) -> Path:
    table = dataset_split.data.table
    write_arrow_table(table, output_path)
    return output_path


def ensure_datasets_dependency():
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required for downloading. "
            "Run: pip install datasets"
        ) from exc
    return load_dataset


def summarize_json_samples(samples: Iterable[dict], limit: int = 2) -> str:
    preview = []
    for index, sample in enumerate(samples):
        if index >= limit:
            break
        preview.append(
            f"[{index}] target={sample.get('target')!r}, "
            f"input={sample.get('input', '')[:80]!r}"
        )
    return "\n".join(preview)
