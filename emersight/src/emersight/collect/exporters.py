"""Span exporters that produce span records."""

from __future__ import annotations

from abc import abstractmethod
from pathlib import Path
from typing import IO, TYPE_CHECKING

from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from emersight.model import SpanRecord

if TYPE_CHECKING:
    from collections.abc import Sequence

    from opentelemetry.sdk.trace import ReadableSpan


class RecordExporter(SpanExporter):
    """Base exporter: converts finished spans to records and stores them."""

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Convert and store a batch of finished spans.

        Args:
            spans: Spans handed over by the span processor.

        Returns:
            Always success; storage errors propagate as exceptions.
        """
        for span in spans:
            self.store(SpanRecord.from_readable_span(span))
        return SpanExportResult.SUCCESS

    @abstractmethod
    def store(self, record: SpanRecord) -> None:
        """Store one record."""

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Flush buffered records; nothing is buffered by default.

        Args:
            timeout_millis: Ignored, the flush is synchronous.

        Returns:
            Always true.
        """
        return True

    def shutdown(self) -> None:
        """Release resources; nothing to release by default."""


class InMemoryCollector(RecordExporter):
    """Keeps the records of a run in a list, for tests and short experiments."""

    def __init__(self) -> None:
        self.records: list[SpanRecord] = []

    def store(self, record: SpanRecord) -> None:
        """Append the record.

        Args:
            record: A finished span.
        """
        self.records.append(record)


class JsonlCollector(RecordExporter):
    """Appends one JSON document per record to a file.

    The file is opened on the first record and closed at shutdown, so an
    instantiated but unused collector leaves no file behind. Lines are
    flushed after every record: a crashed run keeps every span that finished.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file: IO[str] | None = None

    def store(self, record: SpanRecord) -> None:
        """Write the record as one line.

        Args:
            record: A finished span.
        """
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")
        self._file.write(record.model_dump_json(exclude_defaults=True))
        self._file.write("\n")
        self._file.flush()

    def shutdown(self) -> None:
        """Close the file."""
        if self._file is not None:
            self._file.close()
            self._file = None
