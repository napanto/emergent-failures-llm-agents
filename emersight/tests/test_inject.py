from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from emersight.inject import PoisonedWrite
from emersight.inject.langgraph import PromptPerturbation


def flip(value: dict[str, Any]) -> dict[str, Any]:
    return {**value, "claim": "wrong"}


def test_poisoned_write_hits_the_chosen_write_only() -> None:
    fault = PoisonedWrite("notes/findings", flip, at_write=2)
    assert fault("r", "notes/other", {"claim": "a"}) is None
    assert fault("r", "notes/findings", {"claim": "a"}) is None
    hit = fault("r", "notes/findings", {"claim": "b"})
    assert hit is not None
    assert hit.fault == "poisoned_write"
    assert hit.payload == {"claim": "wrong"}
    assert fault("r", "notes/findings", {"claim": "c"}) is None
    assert (fault.seen, fault.applied) == (3, 1)


def test_poisoned_write_can_target_one_agent() -> None:
    fault = PoisonedWrite("k", flip, agent="researcher", fault="bad")
    assert fault("planner", "k", {}) is None
    hit = fault("researcher", "k", {})
    assert hit is not None
    assert hit.fault == "bad"
    assert fault.seen == 1


def test_prompt_perturbation_is_persistent_by_default() -> None:
    fault = PromptPerturbation("researcher", "ask the planner first", from_activation=2)
    channel: list[BaseMessage] = [HumanMessage(content="task")]
    assert fault("planner", channel) is None
    assert fault("researcher", channel) is None
    hit = fault("researcher", channel)
    assert hit is not None
    assert hit.fault == "prompt_perturbation"
    assert [m.content for m in hit.payload] == ["task", "ask the planner first"]
    assert isinstance(hit.payload[-1], HumanMessage)
    assert channel == [HumanMessage(content="task")]
    assert fault("researcher", channel) is not None
    assert (fault.seen, fault.applied) == (3, 2)


def test_prompt_perturbation_once_and_custom_message() -> None:
    fault = PromptPerturbation(
        "a", "note", persistent=False, fault="one_off", make_message=SystemMessage
    )
    first = fault("a", [AIMessage(content="x")])
    assert first is not None
    assert isinstance(first.payload[-1], SystemMessage)
    assert fault("a", []) is None
    assert fault.applied == 1


def test_activation_counts_start_at_one() -> None:
    with pytest.raises(ValueError, match="one"):
        PromptPerturbation("a", "t", from_activation=0)
    with pytest.raises(ValueError, match="one"):
        PoisonedWrite("k", flip, at_write=0)
