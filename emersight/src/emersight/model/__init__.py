"""Telemetry vocabulary: span kinds, attribute names and the span record.

Everything the substrate emits is named here and nowhere else. The names live
under the ``emersight.`` namespace rather than directly under the
OpenTelemetry ``gen_ai.`` namespace because the GenAI semantic conventions are
pre-stable; keeping a single mapping point lets the code follow upstream
renames without touching the adapters or the analyses.
"""

from emersight.model.digest import digest, normalise_text
from emersight.model.kinds import Attr, GenAI, SpanKind
from emersight.model.record import AttributeValue, SpanRecord
from emersight.model.signals import CONVENTIONAL_FLOOR, Signal, without

__all__ = [
    "CONVENTIONAL_FLOOR",
    "Attr",
    "AttributeValue",
    "GenAI",
    "Signal",
    "SpanKind",
    "SpanRecord",
    "digest",
    "normalise_text",
    "without",
]
