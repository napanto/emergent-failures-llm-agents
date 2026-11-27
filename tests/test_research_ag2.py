"""Cross-framework request and effect equality through native GroupChat execution."""

from collections.abc import Sequence

import pytest
from emersight.replay import Message, ScriptedModel
from evaluation.recording import canonical
from evaluation.research_graph import analyze_graphs
from evaluation.research_pilot import encoded
from workloads.research import Condition, run_task

from tests.test_research_recording import TASK
from tests.test_research_review import reviewed_policy


@pytest.mark.parametrize(
    "condition", ["control", "benign_check", "delegation_perturbation", "value_substitution"]
)
@pytest.mark.parametrize("seed", range(12))
def test_native_ag2_preserves_the_research_contract(condition: Condition, seed: int) -> None:
    captured: dict[str, list[str]] = {"langgraph": [], "ag2": []}
    results = {}
    for framework in ("langgraph", "ag2"):

        def policy(messages: Sequence[Message], framework: str = framework) -> str:
            captured[framework].append(canonical([m.model_dump() for m in messages]))
            return reviewed_policy(messages)

        results[framework] = run_task(
            TASK,
            ScriptedModel(policy),
            seed=seed,
            condition=condition,
            version=4,
            exact_titles=True,
            framework=framework,
        )
    assert captured["langgraph"] == captured["ag2"]
    assert encoded(results["langgraph"].effects()) == encoded(results["ag2"].effects())
    for framework in ("langgraph", "ag2"):
        score = analyze_graphs(results[framework])
        full = score["full"]
        assert isinstance(full, dict)
        assert full["read_from"]["fp"] == 0
        assert full["read_from"]["fn"] == 0


def test_native_ag2_retains_invalid_actions_and_the_same_turn_bound() -> None:
    first = run_task(TASK, ScriptedModel(lambda _: "invalid"), seed=0, version=4, max_turns=3)
    other = run_task(
        TASK, ScriptedModel(lambda _: "invalid"), seed=0, version=4, max_turns=3, framework="ag2"
    )
    assert other.outcome == "turn_limit"
    assert encoded(other.effects()) == encoded(first.effects())
