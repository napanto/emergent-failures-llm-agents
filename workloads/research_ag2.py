"""Native AG2 Classic orchestration for the shared research-workload contract."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from autogen import Agent as NativeAgent
from autogen import ConversableAgent, GroupChat, GroupChatManager
from emersight.collect import InMemoryCollector, PayloadStore, Recording
from emersight.instrument.ag2 import CONTEXT_KEY, AG2Adapter, NativeMessage, metadata
from emersight.instrument.hooks import BeforeWrite, Perturbation
from emersight.instrument.langgraph import BeforeTurn, TracedStore
from emersight.instrument.model import TracedModel
from emersight.instrument.tool import traced_tool
from emersight.replay import ChatModel, Scheduler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.store.base import BaseStore
from opentelemetry.trace import Span

if TYPE_CHECKING:
    from workloads.research import ResearchNode, State
    from workloads.research_observation import Mode


def from_native(messages: list[NativeMessage]) -> list[BaseMessage]:
    """Use native delivered histories while preserving the shared visible speaker contract."""
    result: list[BaseMessage] = []
    for value in messages:
        name = str(value.get("name", "human"))
        content = value.get("content")
        if not isinstance(content, str):
            raise ValueError("the research contract requires text messages")
        info = metadata(value)
        extras: dict[str, Any] = {
            "native_context": copy.deepcopy(value.get("context", {})),
            **{k: info[k] for k in ("kind", "to") if k in info},
        }
        ident = info.get("message_id")
        message = (
            HumanMessage(content=content, additional_kwargs=extras)
            if name == "human"
            else AIMessage(content=content, name=name, id=ident, additional_kwargs=extras)
        )
        result.append(message)
    return result


def to_native(message: BaseMessage) -> NativeMessage:
    """Transport declared intent through AG2's supported context field."""
    context = copy.deepcopy(message.additional_kwargs.get("native_context", {}))
    info = dict(context.get(CONTEXT_KEY, {}))
    info.update(
        {k: message.additional_kwargs[k] for k in ("kind", "to") if k in message.additional_kwargs}
    )
    if message.id is not None:
        info["message_id"] = message.id
    context[CONTEXT_KEY] = info
    return {"content": message.content, "name": message.name or message.type, "context": context}


class AG2Observation:
    """Reuse model/tool/store seams while native AG2 controls activations and messages."""

    def __init__(
        self,
        mode: Mode,
        collector: InMemoryCollector,
        scheduler: Scheduler,
        *,
        roles: tuple[str, ...],
        before_turn: BeforeTurn,
        before_write: BeforeWrite | None,
        payloads: PayloadStore | None,
    ) -> None:
        if mode != "full":
            raise ValueError("AG2 research execution currently requires full observation")
        self.recording = Recording(collector)
        self.tracer = self.recording.tracer
        self.scheduler = scheduler
        self.payloads = payloads

        def before_reply(
            name: str, messages: list[NativeMessage]
        ) -> Perturbation[list[NativeMessage]] | None:
            change = before_turn(name, from_native(messages))
            return (
                Perturbation(fault=change.fault, payload=[to_native(m) for m in change.payload])
                if change is not None
                else None
            )

        self.adapter = AG2Adapter(
            self.tracer,
            roles={r: r for r in roles},
            workflow="research-team",
            before_reply=before_reply,
            before_write=before_write,
            payloads=payloads,
            scheduler=scheduler,
        )

    def __enter__(self) -> Self:
        """Enter the private recording scope."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close and flush the recording."""
        self.recording.close()

    def store(self, inner: BaseStore) -> BaseStore:
        """Hold the application store implementation fixed across frameworks."""
        return TracedStore(inner, self.adapter.memory, self.scheduler)

    def model(self, inner: ChatModel) -> ChatModel:
        """Apply the same provider-independent model seam."""
        return TracedModel(inner, self.tracer, payloads=self.payloads, scheduler=self.scheduler)

    def tool[**P, R](self, fn: Callable[P, R]) -> Callable[P, R]:
        """Apply the same search-tool seam."""
        return traced_tool(
            self.tracer, "search_documents", payloads=self.payloads, scheduler=self.scheduler
        )(fn)

    def run(self) -> AbstractContextManager[Span]:
        """Open a system run around native GroupChat execution."""
        return self.adapter.run()

    def invoke(self, nodes: Mapping[str, ResearchNode], initial: State, max_turns: int) -> State:
        """Execute native speaker selection, replies and delivered conversation histories."""
        state = copy.deepcopy(initial)
        next_role = "planner"
        options: dict[str, Any] = {
            "llm_config": False,
            "human_input_mode": "NEVER",
            "code_execution_config": False,
            "silent": True,
        }
        agents = {name: self.adapter.create_agent(name, **options) for name in nodes}
        human = ConversableAgent("human", **options)

        def bind(name: str) -> Callable[..., tuple[bool, NativeMessage]]:
            def reply(
                recipient: NativeAgent,
                messages: list[NativeMessage],
                sender: NativeAgent | None,
                config: object,
            ) -> tuple[bool, NativeMessage]:
                nonlocal next_role
                actual = from_native(messages)
                local: State = {**state, "messages": actual}
                transition = nodes[name](local)
                update = transition.update
                if not isinstance(update, dict) or not isinstance(transition.goto, str):
                    raise ValueError("research nodes must return a single controlled transition")
                state["turns"], state["final"], state["visited"] = (
                    update["turns"],
                    update["final"],
                    update["visited"],
                )
                next_role = transition.goto
                outgoing = update["messages"]
                if len(outgoing) != 1 or not isinstance(outgoing[0], BaseMessage):
                    raise ValueError(
                        "research nodes must emit one text message per completed action"
                    )
                return True, to_native(outgoing[0])

            return reply

        for name, agent in agents.items():
            agent.register_reply([NativeAgent, None], bind(name), remove_other_reply_funcs=True)

        def select(last: NativeAgent, group: GroupChat) -> NativeAgent | None:
            return agents.get(next_role)

        group = GroupChat(
            agents=[human, *agents.values()],
            messages=[],
            max_round=max_turns + 1,
            speaker_selection_method=select,
            allow_repeat_speaker=True,
            send_introductions=False,
            enable_clear_history=False,
        )
        manager = GroupChatManager(
            groupchat=group,
            **options,
            is_termination_msg=lambda m: state["final"] is not None or state["turns"] >= max_turns,
        )
        human.initiate_chat(manager, message=to_native(initial["messages"][0]), silent=True)
        state["messages"] = from_native(group.messages)
        if len(group.messages) != state["turns"] + 1:
            raise ValueError("native group history differs from the accepted action history")
        return state
