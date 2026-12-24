"""Simple JSON Lines (.jsonl) read, write, and append helpers.

Each line in a .jsonl file is one valid JSON object matching a Pydantic model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def save_jsonl(records: Sequence[BaseModel], path: Path | str) -> Path:
    """Write a sequence of Pydantic models to a JSONL file (overwriting if it exists)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [record.model_dump_json() for record in records]
    content = "\n".join(lines) + ("\n" if lines else "")
    target.write_text(content, encoding="utf-8")
    return target


def append_jsonl(record: BaseModel, path: Path | str) -> Path:
    """Append a single Pydantic model as one line to a JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")
    return target


def load_jsonl(model_cls: type[T], path: Path | str) -> list[T]:
    """Read and validate every non-empty line in a JSONL file into Pydantic models."""
    source = Path(path)
    if not source.exists():
        return []
    records: list[T] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(model_cls.model_validate_json(stripped))
    return records
