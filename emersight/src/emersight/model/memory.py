"""Shared eligibility rules for memory effects and data-value provenance."""

from emersight.model.kinds import Attr, SpanKind
from emersight.model.record import SpanRecord


def accepted_write(record: SpanRecord) -> bool:
    """Recognize acknowledged writes, retaining the declared legacy assumption.

    Older streams omit effect metadata. Treating those writes as accepted keeps
    their existing contract; it does not retroactively verify their store effects.
    """
    return record.kind == SpanKind.MEMORY_WRITE and record.attributes.get(Attr.MEMORY_EFFECT) in (
        None,
        "accepted",
    )


def memory_reference(record: SpanRecord) -> tuple[str, int] | None:
    """Return a positive, eligible key/version reference or explicit missingness."""
    if record.kind == SpanKind.MEMORY_WRITE and not accepted_write(record):
        return None
    if (
        record.kind == SpanKind.MEMORY_READ
        and record.attributes.get(f"{Attr.MEMORY_KEY}.found") is False
    ):
        return None
    key = record.attributes.get(Attr.MEMORY_KEY)
    version = record.attributes.get(Attr.MEMORY_VERSION)
    return (key, version) if isinstance(key, str) and type(version) is int and version > 0 else None
