"""The chat-model interface every backend implements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from emersight.replay.messages import Completion, Message, Params


class ChatModel(Protocol):
    """A synchronous chat completion backend.

    Implementations are the hosted-API client, the scripted backend used in
    tests and deterministic workloads, and the wrappers that add caching and
    tracing around any of them.
    """

    @property
    def model_id(self) -> str:
        """Identifier of the model, part of the cache key."""

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Answer a prompt.

        Args:
            messages: The prompt, in order.
            params: Sampling parameters; defaults are deterministic.

        Returns:
            The completion.
        """


class ScriptedModel:
    """A backend whose answers come from a policy function.

    Used by tests and by workloads that run deterministically without any
    model, for instance to give fault injection an exact ground truth.
    """

    def __init__(
        self, policy: Callable[[Sequence[Message]], str], model_id: str = "scripted"
    ) -> None:
        self._policy = policy
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        """Identifier of the scripted backend."""
        return self._model_id

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Apply the policy to the prompt.

        Args:
            messages: The prompt, in order.
            params: Ignored; the policy is deterministic by construction.

        Returns:
            The policy's answer as a completion.
        """
        from emersight.replay.messages import Completion

        return Completion(text=self._policy(messages), model=self._model_id, finish_reason="stop")
