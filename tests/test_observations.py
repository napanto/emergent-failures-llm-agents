"""Replay allocation must not become a predictor of the intervention boundary."""

from dataclasses import replace

from emersight.model import Attr
from emersight.replay import ScriptedModel
from evaluation.observations import structural_observations
from evaluation.research_graph import analyze_graphs
from workloads.research import run_task

from tests.test_research_recording import TASK, policy


def test_cache_markers_and_clock_scale_do_not_change_the_structural_view() -> None:
    run = run_task(TASK, ScriptedModel(policy), seed=1)
    changed = [
        r.model_copy(
            update={
                "start_ns": r.start_ns * 3 + 71,
                "end_ns": r.end_ns * 3 + 71,
                "attributes": {
                    **r.attributes,
                    Attr.MODEL_CACHED: True,
                    Attr.INJECTED: True,
                    Attr.INJECTED_FAULT: "test",
                },
            }
        )
        for r in run.spans
    ]
    assert structural_observations(changed) == structural_observations(run.spans)
    assert run.spans != changed


def test_timing_free_view_preserves_observed_graph_relationships() -> None:
    run = run_task(TASK, ScriptedModel(policy), seed=1, condition="value_substitution")
    view = structural_observations(run.spans)
    assert analyze_graphs(replace(run, spans=view)) == analyze_graphs(run)
    assert all(Attr.MODEL_CACHED not in r.attributes for r in view)
    assert all(Attr.INJECTED not in r.attributes for r in view)
    assert all(Attr.INJECTED_FAULT not in r.attributes for r in view)
