"""Native AG2 Classic reply, send and GroupChat integration."""

from typing import Any

import pytest
from autogen import Agent as NativeAgent
from autogen import ConversableAgent, GroupChat, GroupChatManager

from emersight.collect import InMemoryCollector, Recording
from emersight.detect import circular_delegation
from emersight.graph import CausalGraph
from emersight.instrument.ag2 import CONTEXT_KEY, AG2Adapter
from emersight.model import Attr, SpanKind


def test_native_groupchat_records_reply_activations_and_declared_delegations() -> None:
    collector = InMemoryCollector()
    activations = []
    with Recording(collector) as recording:
        adapter = AG2Adapter(recording.tracer)
        options: dict[str, Any] = {
            "llm_config": False,
            "human_input_mode": "NEVER",
            "code_execution_config": False,
        }
        a, b = (adapter.create_agent(name, **options) for name in ("a", "b"))
        human = ConversableAgent("human", **options)

        def reply(
            recipient: NativeAgent, messages: list[dict[str, Any]], sender: NativeAgent, config: Any
        ) -> tuple[bool, dict[str, Any]]:
            activations.append(recipient.name)
            final = len(activations) == 3
            other = "b" if recipient.name == "a" else "a"
            return True, {
                "content": "done" if final else "continue",
                "context": {CONTEXT_KEY: {"kind": "message" if final else "delegate", "to": other}},
            }

        for agent in (a, b):
            agent.register_reply([NativeAgent, None], reply, remove_other_reply_funcs=True)

        def select(last: NativeAgent, group: GroupChat) -> NativeAgent:
            return a if len(activations) % 2 == 0 else b

        group = GroupChat(
            agents=[human, a, b],
            messages=[],
            max_round=5,
            speaker_selection_method=select,
            allow_repeat_speaker=True,
        )
        manager = GroupChatManager(
            groupchat=group,
            llm_config=False,
            human_input_mode="NEVER",
            is_termination_msg=lambda m: m.get("content") == "done",
            silent=True,
        )
        with adapter.run():
            human.initiate_chat(manager, message="start", silent=True)
    assert activations == ["a", "b", "a"]
    graph = CausalGraph(collector.records)
    assert len(graph.spans(SpanKind.AGENT_TURN)) == 3
    assert len(graph.spans(SpanKind.AGENT_DELEGATE)) == 2
    assert len(graph.spans(SpanKind.AGENT_MESSAGE)) == 1
    assert len(circular_delegation(graph)) == 1
    for record in graph.spans(SpanKind.AGENT_DELEGATE):
        assert graph.turn_of(record.span_id) is not None
    assert len(group.messages) == 4
    assert group.messages[-1]["content"] == "done"


def test_reply_failure_closes_the_native_turn_and_propagates() -> None:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        adapter = AG2Adapter(recording.tracer)
        agent = adapter.create_agent(
            "a", llm_config=False, human_input_mode="NEVER", code_execution_config=False
        )

        def fail_reply(
            recipient: NativeAgent,
            messages: list[dict[str, Any]],
            sender: NativeAgent | None,
            config: Any,
        ) -> tuple[bool, str]:
            raise RuntimeError("controlled reply failure")

        agent.register_reply([NativeAgent, None], fail_reply, remove_other_reply_funcs=True)
        with adapter.run(), pytest.raises(RuntimeError, match="controlled reply failure"):
            agent.generate_reply(messages=[{"role": "user", "content": "start"}])
    turns = [r for r in collector.records if r.kind == SpanKind.AGENT_TURN]
    assert len(turns) == 1
    assert turns[0].status == "error"
    assert turns[0].attributes[Attr.AGENT_ID] == "a"
