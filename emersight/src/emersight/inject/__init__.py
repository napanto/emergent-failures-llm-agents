"""Fault injection.

Controlled perturbations at the seams the telemetry observes, applied
through the hook points of the adapters so that every injected event is
marked in the trace: a poisoned write at the memory interface, and, per
framework, a prompt perturbation at the message bus (see
:mod:`emersight.inject.langgraph`). Injection gives the ground truth that
natural runs lack; faults at the tool gateway are the next addition.
"""

from emersight.inject.memory import PoisonedWrite

__all__ = ["PoisonedWrite"]
