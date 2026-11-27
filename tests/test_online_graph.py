"""Native callback delivery, independent effects and online relation completeness."""

from typing import Literal

import pytest
from emersight.graph import CausalGraph
from emersight.replay import ScriptedModel
from evaluation.online_graph import (
    LiveGraph,
    delayed_order,
    observations,
    relations,
    verify_prefixes,
)
from workloads.research import Condition, run_task

from tests.test_research_recording import TASK
from tests.test_research_review import reviewed_policy


@pytest.mark.parametrize("framework", ["langgraph", "ag2"])
@pytest.mark.parametrize(
    "condition", ["control", "benign_check", "delegation_perturbation", "value_substitution"]
)
def test_native_callbacks_reconstruct_every_prefix(
    framework: Literal["langgraph", "ag2"],
    condition: Condition,
) -> None:
    receiver = LiveGraph()
    run = run_task(
        TASK,
        ScriptedModel(reviewed_policy),
        seed=3,
        condition=condition,
        version=4,
        exact_titles=True,
        framework=framework,
        on_span=receiver.receive,
    )
    assert not receiver.errors
    assert len(receiver.records) == len(run.spans)
    assert relations(receiver.builder.snapshot()) == relations(
        CausalGraph([observations(r) for r in run.spans])
    )
    for order in (receiver.records, delayed_order(receiver.records, 12)):
        checked = verify_prefixes(run, order)
        assert checked["batch_mismatched_prefixes"] == 0
        assert checked["false_data_edge_prefix_occurrences"] == 0
        assert checked["missed_available_data_edge_prefix_occurrences"] == 0
        assert checked["final_pending"] == {"containment": 0, "causes": 0, "data": 0}
