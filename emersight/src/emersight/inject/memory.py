"""Faults at the memory interface."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from emersight.instrument.hooks import Perturbation

if TYPE_CHECKING:
    from collections.abc import Callable


class PoisonedWrite:
    """Replace the value of a chosen write before it reaches the store.

    The fault applies to the n-th write of ``key`` (counted from one), by
    any agent or by ``agent`` only, and to that write alone. The write span
    is marked with the fault name by the memory tracer, which is the ground
    truth the experiments score against. Register the instance as the
    ``before_write`` hook of an adapter.
    """

    def __init__(
        self,
        key: str,
        transform: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        agent: str | None = None,
        at_write: int = 1,
        fault: str = "poisoned_write",
    ) -> None:
        if at_write < 1:
            msg = "at_write counts from one"
            raise ValueError(msg)
        self.key = key
        self.transform = transform
        self.agent = agent
        self.at_write = at_write
        self.fault = fault
        self.seen = 0
        self.applied = 0

    def __call__(
        self, agent: str | None, key: str, value: dict[str, Any]
    ) -> Perturbation[dict[str, Any]] | None:
        """The hook: decide whether this write is the one to poison.

        Args:
            agent: The writing agent.
            key: The memory key.
            value: The value about to be stored.

        Returns:
            The perturbation, or ``None`` to let the write pass.
        """
        if key != self.key or (self.agent is not None and agent != self.agent):
            return None
        self.seen += 1
        if self.seen != self.at_write:
            return None
        self.applied += 1
        return Perturbation(self.fault, self.transform(value))
