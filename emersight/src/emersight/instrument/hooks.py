"""Hook points at the seams, used by fault injection.

A hook sees an event about to happen and either lets it pass (``None``) or
returns a :class:`Perturbation`: the replacement payload and the name of
the fault, which the adapter records on the span so that every injected
event is marked in the trace.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Perturbation[T]:
    """A replacement payload produced by a fault."""

    fault: str
    payload: T


type BeforeWrite = Callable[[str | None, str, dict[str, Any]], Perturbation[dict[str, Any]] | None]
"""Sees ``(agent id, memory key, value)`` before a write reaches the store."""
