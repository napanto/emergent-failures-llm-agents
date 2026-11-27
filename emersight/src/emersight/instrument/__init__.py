"""Instrumentation at the three seams.

The framework-independent part lives here: the executing-agent context, the
payload digest (defined with the vocabulary), the hook points used by fault
injection, and the wrappers
for the tool gateway (:func:`traced_tool`), the memory interface
(:class:`MemoryTracer`) and the agent core (:class:`TracedModel`). A
framework adapter, one subpackage per framework installed through the
matching optional extra, hooks the framework's execution (agent
activations, message exchange, control transfer, its store) and emits the
message-bus spans; it maps framework events to the vocabulary and nothing
else, so that a framework upgrade touches one module.
"""

from emersight.instrument.context import (
    Agent,
    agent_scope,
    current_agent,
    fail,
    run_span,
    tag_agent,
)
from emersight.instrument.hooks import BeforeWrite, Perturbation
from emersight.instrument.memory import MemoryTracer, PreparedWrite
from emersight.instrument.model import TracedModel
from emersight.instrument.tool import traced_tool
from emersight.model.digest import digest, normalise_text

__all__ = [
    "Agent",
    "BeforeWrite",
    "MemoryTracer",
    "Perturbation",
    "PreparedWrite",
    "TracedModel",
    "agent_scope",
    "current_agent",
    "digest",
    "fail",
    "normalise_text",
    "run_span",
    "tag_agent",
    "traced_tool",
]
