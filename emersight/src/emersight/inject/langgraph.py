"""Faults at the message bus of a LangGraph application."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import BaseMessage, HumanMessage

from emersight.instrument.hooks import Perturbation

if TYPE_CHECKING:
    from collections.abc import Callable


class PromptPerturbation:
    """Add a message to what one agent sees, from a chosen activation on.

    The message is appended to the channel the agent's activation receives
    and to nothing else: the shared state is untouched, and the turn span is
    marked with the fault name by the adapter. From ``from_activation``
    (counted from one) the perturbation applies to every activation of the
    agent when ``persistent``, or to that one only. Register the instance as
    the ``before_turn`` hook of the adapter.
    """

    def __init__(
        self,
        agent: str,
        text: str,
        *,
        from_activation: int = 1,
        persistent: bool = True,
        fault: str = "prompt_perturbation",
        make_message: Callable[[str], BaseMessage] = HumanMessage,
    ) -> None:
        if from_activation < 1:
            msg = "from_activation counts from one"
            raise ValueError(msg)
        self.agent = agent
        self.text = text
        self.from_activation = from_activation
        self.persistent = persistent
        self.fault = fault
        self._make_message = make_message
        self.seen = 0
        self.applied = 0

    def __call__(
        self, agent: str, messages: list[BaseMessage]
    ) -> Perturbation[list[BaseMessage]] | None:
        """The hook: decide whether this activation is perturbed.

        Args:
            agent: The agent about to run.
            messages: The channel it would see.

        Returns:
            The perturbation, or ``None`` to let the activation pass.
        """
        if agent != self.agent:
            return None
        self.seen += 1
        due = (
            self.seen >= self.from_activation
            if self.persistent
            else self.seen == self.from_activation
        )
        if not due:
            return None
        self.applied += 1
        return Perturbation(self.fault, [*messages, self._make_message(self.text)])
