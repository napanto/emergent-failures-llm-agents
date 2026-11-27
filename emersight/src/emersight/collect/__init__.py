"""Collection of the span stream.

Exporters deliver spans from the instrumented process to storage, as
:class:`~emersight.model.SpanRecord` objects: an in-process list for tests
and short runs, or a JSONL file for stored streams. A :class:`Recording`
scopes a tracer provider to one run. Readers load stored streams back for
analysis. A :class:`PayloadStore`, opt-in, keeps the content behind the
digests outside the span stream.
"""

from emersight.collect.exporters import InMemoryCollector, JsonlCollector, RecordExporter
from emersight.collect.jsonl import iter_jsonl, read_jsonl, write_jsonl
from emersight.collect.payloads import PayloadStore, capture
from emersight.collect.recording import Recording

__all__ = [
    "InMemoryCollector",
    "JsonlCollector",
    "PayloadStore",
    "RecordExporter",
    "Recording",
    "capture",
    "iter_jsonl",
    "read_jsonl",
    "write_jsonl",
]
