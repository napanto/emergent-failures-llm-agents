"""Reading and writing stored span streams."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from emersight.model import SpanRecord

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


def iter_jsonl(path: str | Path) -> Iterator[SpanRecord]:
    """Yield the records of a JSONL file in file order.

    Args:
        path: File written by :class:`~emersight.collect.JsonlCollector`.

    Yields:
        One record per non-empty line.
    """
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield SpanRecord.model_validate_json(line)


def read_jsonl(path: str | Path) -> list[SpanRecord]:
    """Load a JSONL file into a list, in file order.

    Args:
        path: File written by :class:`~emersight.collect.JsonlCollector`.

    Returns:
        All records of the file.
    """
    return list(iter_jsonl(path))


def write_jsonl(records: Iterable[SpanRecord], path: str | Path) -> int:
    """Write records to a JSONL file, replacing any existing content.

    Args:
        records: Records to write, in the order they should be stored.
        path: Destination; parent directories are created.

    Returns:
        The number of records written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(record.model_dump_json(exclude_defaults=True))
            file.write("\n")
            count += 1
    return count
