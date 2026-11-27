"""Causality-aware observability substrate for multi-agent LLM systems.

The package interposes at the three seams that agent frameworks share (message
bus, tool gateway, memory interface), emits OpenTelemetry spans carrying agent
identity, a causal parent and a semantic digest, reconstructs a causal
interaction graph from the span stream, and runs detectors over that graph.

Subpackages, in pipeline order:

- :mod:`emersight.model` -- span kinds and attribute names (the telemetry vocabulary).
- :mod:`emersight.instrument` -- framework adapters that emit the spans.
- :mod:`emersight.collect` -- exporters and storage for the span stream.
- :mod:`emersight.graph` -- causal-graph construction.
- :mod:`emersight.detect` -- structural detectors over the graph.
- :mod:`emersight.judge` -- taxonomy-calibrated judge for flagged episodes.
- :mod:`emersight.inject` -- fault injection at the same three seams.
- :mod:`emersight.replay` -- record-and-replay of model calls for determinism.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("emersight")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    __version__ = "0.0.0"

__all__ = ["__version__"]
