"""No fault labels or replay timing may enter the literature-baseline mapping."""

from dataclasses import replace

from emersight.model import Attr, SpanKind
from emersight.replay import ScriptedModel
from evaluation.telemetry_baseline import map_observations
from workloads.research import run_task

from tests.test_research_recording import TASK, policy


def test_mapping_ignores_allocation_flags_and_preserves_actual_token_usage() -> None:
    run = run_task(TASK, ScriptedModel(policy), seed=1)
    changed = [
        r.model_copy(
            update={
                "attributes": {
                    **r.attributes,
                    Attr.INJECTED: True,
                    Attr.INJECTED_FAULT: "secret-reference",
                    Attr.MODEL_CACHED: True,
                }
            }
        )
        for r in run.spans
    ]
    baseline, eligible = map_observations(run.spans)
    altered, altered_eligible = map_observations(changed)
    assert baseline == altered
    assert eligible == altered_eligible
    assert "secret-reference" not in str(altered)
    assert not eligible["cost_explosion"]


def test_missing_tool_signatures_are_not_treated_as_observed_identical_arguments() -> None:
    run = run_task(
        TASK, ScriptedModel(lambda _: '{"action":"search","query":"Alpha"}'), seed=0, max_turns=5
    )
    records = [
        r.model_copy(
            update={"attributes": {k: v for k, v in r.attributes.items() if k != Attr.DIGEST_IN}}
        )
        if r.kind == SpanKind.TOOL_EXECUTE
        else r
        for r in run.spans
    ]
    _, complete = map_observations(run.spans)
    _, incomplete = map_observations(replace(run, spans=records).spans)
    assert complete["infinite_retry"]
    assert not incomplete["infinite_retry"]
