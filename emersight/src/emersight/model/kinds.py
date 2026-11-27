"""Span kinds and attribute keys of the telemetry model."""

from enum import StrEnum
from typing import Final

NAMESPACE: Final = "emersight"


class SpanKind(StrEnum):
    """Semantic kinds of the spans the substrate emits.

    Each value is the ``span.name`` used on the wire. Kinds are grouped by the
    architectural seam at which they are captured; the agent core group covers
    what happens inside one agent between two seams, and the system group the
    invocation of the whole application, which is the root of a run's trace.
    """

    # System
    SYSTEM_RUN = "system.run"
    # Agent core
    AGENT_TURN = "agent.turn"
    AGENT_PLAN_STEP = "agent.plan_step"
    MODEL_COMPLETE = "model.complete"
    # Message bus
    AGENT_MESSAGE = "agent.message"
    AGENT_DELEGATE = "agent.delegate"
    AGENT_VERIFY = "agent.verify"
    # Tool gateway
    TOOL_EXECUTE = "tool.execute"
    # Memory interface
    MEMORY_READ = "memory.read"
    MEMORY_WRITE = "memory.write"


class Attr:
    """Attribute keys attached to spans, all under :data:`NAMESPACE`.

    ``CAUSAL_PARENT`` holds the span id of the event that caused the annotated
    one when that event belongs to another agent. The native parent encodes
    span nesting, which this adapter assigns from the activation stack;
    OpenTelemetry itself also supports propagated parents and span links
    across process boundaries. ``OP`` and ``SEQ`` are
    the identity and the admission position of an operation at a seam, a
    logical clock over the run that does not depend on wall-clock time; the
    ordered sequence of them is the run's schedule. ``CLAIM_IDS`` and
    ``CLAIM_DIGESTS`` are two aligned lists on a message or write: the
    identifiers of the claims the content states and the digest of each
    claim's stated content, so that two publications of one identifier can be
    compared without the payload.
    """

    AGENT_ID: Final = f"{NAMESPACE}.agent.id"
    AGENT_ROLE: Final = f"{NAMESPACE}.agent.role"
    CAUSAL_PARENT: Final = f"{NAMESPACE}.causal.parent"
    CONTROL_NEXT: Final = f"{NAMESPACE}.control.next"
    MESSAGE_ID: Final = f"{NAMESPACE}.message.id"
    MESSAGE_TO: Final = f"{NAMESPACE}.message.to"
    TOOL_NAME: Final = f"{NAMESPACE}.tool.name"
    MEMORY_KEY: Final = f"{NAMESPACE}.memory.key"
    MEMORY_VERSION: Final = f"{NAMESPACE}.memory.version"
    MEMORY_EFFECT: Final = f"{NAMESPACE}.memory.effect"
    MEMORY_PROVENANCE_REASON: Final = f"{NAMESPACE}.memory.provenance.reason"
    OP: Final = f"{NAMESPACE}.op"
    SEQ: Final = f"{NAMESPACE}.seq"
    SEQ_END: Final = f"{NAMESPACE}.seq.end"
    MODEL_ID: Final = f"{NAMESPACE}.model.id"
    MODEL_CACHED: Final = f"{NAMESPACE}.model.cached"
    MODEL_PROMPT_TOKENS: Final = f"{NAMESPACE}.model.prompt_tokens"
    MODEL_COMPLETION_TOKENS: Final = f"{NAMESPACE}.model.completion_tokens"
    DIGEST: Final = f"{NAMESPACE}.digest"
    DIGEST_IN: Final = f"{NAMESPACE}.digest.in"
    CLAIM_IDS: Final = f"{NAMESPACE}.claim.ids"
    CLAIM_DIGESTS: Final = f"{NAMESPACE}.claim.digests"
    INJECTED: Final = f"{NAMESPACE}.injected"
    INJECTED_FAULT: Final = f"{NAMESPACE}.injected.fault"


class GenAI:
    """Attribute keys and values of the OpenTelemetry GenAI semantic conventions.

    Every span the substrate emits also carries the convention attributes
    that apply to it, so that a backend or an analysis keyed on
    ``gen_ai.operation.name`` reads the stream as ordinary GenAI telemetry.
    The conventions (status Development, 2026) define workflow, agent, plan,
    inference, tool and memory operations; the message bus, the cross-agent
    causal link, memory versions and the injection marker are the extension.
    """

    OPERATION_NAME: Final = "gen_ai.operation.name"
    AGENT_NAME: Final = "gen_ai.agent.name"
    WORKFLOW_NAME: Final = "gen_ai.workflow.name"
    PROVIDER_NAME: Final = "gen_ai.provider.name"
    REQUEST_MODEL: Final = "gen_ai.request.model"
    RESPONSE_MODEL: Final = "gen_ai.response.model"
    INPUT_TOKENS: Final = "gen_ai.usage.input_tokens"
    OUTPUT_TOKENS: Final = "gen_ai.usage.output_tokens"
    TOOL_NAME: Final = "gen_ai.tool.name"
    TOOL_TYPE: Final = "gen_ai.tool.type"
    MEMORY_STORE_ID: Final = "gen_ai.memory.store.id"
    MEMORY_RECORD_ID: Final = "gen_ai.memory.record.id"
    ERROR_TYPE: Final = "error.type"

    OP_INVOKE_WORKFLOW: Final = "invoke_workflow"
    OP_INVOKE_AGENT: Final = "invoke_agent"
    OP_PLAN: Final = "plan"
    OP_CHAT: Final = "chat"
    OP_EXECUTE_TOOL: Final = "execute_tool"
    OP_SEARCH_MEMORY: Final = "search_memory"
    OP_UPSERT_MEMORY: Final = "upsert_memory"
    OP_DELETE_MEMORY: Final = "delete_memory"
    TOOL_TYPE_FUNCTION: Final = "function"
