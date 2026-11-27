"""Behavioral controls for interleaving, repair and independent references."""

import json
import re
import time
from collections.abc import Sequence
from dataclasses import replace

import pytest
from emersight.graph import CausalGraph, EdgeKind
from emersight.model import Attr, SpanKind
from emersight.replay import Message, ModelCallError, ScriptedModel, schedule_of
from evaluation.software_observations import analyze_software
from evaluation.software_reference import read_from_edges, stale_commits, task_scores
from workloads.software import CONDITIONS, Condition, run_software
from workloads.software_tasks import make_case


def policy(messages: Sequence[Message]) -> str:
    visible = json.loads(messages[-1].content)
    available = [t for t in visible["tasks"] if t["id"] not in visible["snapshot"]["artifacts"]]
    task = available[0]
    match = re.search(r"Add (-?\d+)", task["requirement"])
    assert match is not None
    offset = int(match[1])
    return json.dumps(
        {
            "task": task["id"],
            "steps": [
                {"op": "add", "value": offset},
                {"op": "keep_odd" if "odd" in task["requirement"] else "keep_even"},
            ],
        }
    )


@pytest.mark.parametrize("seed", range(12))
def test_interleavings_separate_lost_writes_from_correct_artifacts(seed: int) -> None:
    case, reference = make_case(seed)
    models = {f"worker-{i}": ScriptedModel(policy) for i in range(2)}
    scores = {}
    for condition in CONDITIONS:
        run = run_software(case, models, seed=seed, condition=condition, timeout=5)
        scores[condition] = task_scores(run, reference)
        assert set(CausalGraph(run.spans).edges(EdgeKind.DATA)) == read_from_edges(run)
        assert schedule_of(run.spans) == list(run.schedule)
    for condition in ("serial", "revalidate", "disjoint"):
        assert scores[condition]["all_tasks_correct"]
        assert scores[condition]["stale_commits"] == 0
        assert scores[condition]["lost_commits"] == 0
    assert scores["overlap"]["correct_final_tasks"] == 1
    assert scores["overlap"]["lost_commits"] == 1
    assert scores["overlap"]["duplicate_task_commits"] == 1
    assert scores["overlap"]["stale_commits"] == 1
    assert scores["revalidate"]["proposal_calls"] == 3
    assert scores["same_value_refresh"]["correct_final_tasks"] == 1
    assert scores["same_value_refresh"]["stale_commits"] == 1


@pytest.mark.parametrize("condition", CONDITIONS)
def test_replay_preserves_effects_when_completion_timing_is_reversed(condition: Condition) -> None:
    case, _ = make_case(23, 4)

    def models(reverse: bool) -> dict[str, ScriptedModel]:
        def delayed(messages: Sequence[Message]) -> str:
            worker = int(json.loads(messages[-1].content)["worker"].split("-")[1])
            time.sleep((3 - worker if reverse else worker) * 0.01)
            return policy(messages)

        return {f"worker-{i}": ScriptedModel(delayed) for i in range(4)}

    first = run_software(case, models(False), seed=3, condition=condition, timeout=5)
    again = run_software(
        case,
        models(True),
        seed=3,
        condition=condition,
        replay_order=list(first.schedule),
        timeout=5,
    )
    assert first.effects() == again.effects()
    assert len(read_from_edges(first)) == len(read_from_edges(again))


def test_corrupt_telemetry_does_not_change_reference_edges() -> None:
    case, _ = make_case(1)
    models = {f"worker-{i}": ScriptedModel(policy) for i in range(2)}
    run = run_software(case, models, seed=0, condition="overlap", timeout=5)
    damaged = replace(
        run,
        spans=tuple(
            r.model_copy(update={"attributes": {**r.attributes, Attr.MEMORY_VERSION: 999}})
            if r.kind == SpanKind.MEMORY_READ
            else r
            for r in run.spans
        ),
    )
    assert read_from_edges(damaged) == read_from_edges(run)
    assert set(CausalGraph(damaged.spans).edges(EdgeKind.DATA)) != read_from_edges(damaged)


def test_same_value_intervening_write_does_not_establish_staleness() -> None:
    case, _ = make_case(2)
    run = run_software(
        case,
        {f"worker-{i}": ScriptedModel(policy) for i in range(2)},
        seed=0,
        condition="overlap",
        timeout=5,
    )
    witness = stale_commits(run)[0]
    memory = list(run.memory)
    for index in witness["intervening"]:
        memory[index] = replace(memory[index], value=memory[witness["read"]].value)
    assert stale_commits(replace(run, memory=tuple(memory))) == []


@pytest.mark.parametrize("backend_failure", [False, True])
def test_failures_are_retained_and_do_not_deadlock_peer_workers(backend_failure: bool) -> None:
    case, reference = make_case(7)

    def failing(messages: Sequence[Message]) -> str:
        if backend_failure:
            raise ModelCallError("controlled transport failure")
        return "invalid JSON"

    models = {"worker-0": ScriptedModel(failing), "worker-1": ScriptedModel(policy)}
    run = run_software(case, models, seed=0, condition="overlap", timeout=5)
    scores = task_scores(run, reference)
    assert scores["invalid_proposals"] == 1
    assert scores["accepted_commits"] == 1
    assert scores["correct_final_tasks"] == 1
    assert scores["stale_commits"] == 0


def test_task_failure_is_not_equated_with_a_concurrency_violation() -> None:
    case, reference = make_case(3)

    def incorrect(messages: Sequence[Message]) -> str:
        result = json.loads(policy(messages))
        result["steps"] = [{"op": "multiply", "value": 0}]
        return json.dumps(result)

    run = run_software(
        case,
        {f"worker-{i}": ScriptedModel(incorrect) for i in range(2)},
        seed=0,
        condition="serial",
        timeout=5,
    )
    scores = task_scores(run, reference)
    assert scores["correct_final_tasks"] == 0
    assert scores["stale_commits"] == 0
    assert scores["lost_commits"] == 0


@pytest.mark.parametrize("seed", range(12))
def test_stale_detection_distinguishes_same_value_refresh_and_explicit_repair(seed: int) -> None:
    case, _ = make_case(seed)
    models = {f"worker-{i}": ScriptedModel(policy) for i in range(2)}
    for condition in CONDITIONS:
        run = run_software(case, models, seed=seed, condition=condition, timeout=5)
        results = analyze_software(run)
        expected = int(condition in {"overlap", "same_value_refresh"})
        for method in ("full", "without_causal", "without_messages", "without_model"):
            assert results[method]["stale_locations"]["tp"] == expected
            assert results[method]["stale_locations"]["fp"] == 0
            assert results[method]["stale_locations"]["fn"] == 0
            assert results[method]["assessed_writes"] == 2
        assert results["without_digests"]["unassessed_writes"] == 2
        assert results["without_digests"]["stale_locations"]["fn"] == expected
        assert results["without_memory"]["stale_locations"]["fn"] == expected
        assert results["version_change_proxy"]["stale_locations"]["fp"] == int(
            condition == "same_value_refresh"
        )
        assert results["genai_memory_ordering"]["read_from"]["fn"] == 0
        assert results["genai_memory_ordering"]["read_from"]["fp"] == 0
        assert analyze_software(replace(run, condition="serial", worker_order=())) == results


def test_corrupted_observed_value_cannot_change_the_stale_reference() -> None:
    case, _ = make_case(1)
    run = run_software(
        case,
        {f"worker-{i}": ScriptedModel(policy) for i in range(2)},
        seed=0,
        condition="overlap",
        timeout=5,
    )
    read = next(r for r in run.spans if r.kind == SpanKind.MEMORY_READ)
    first_writer = run.worker_order[0]
    damaged = replace(
        run,
        spans=tuple(
            r.model_copy(
                update={"attributes": {**r.attributes, Attr.DIGEST: read.attributes[Attr.DIGEST]}}
            )
            if r.kind == SpanKind.MEMORY_WRITE and r.agent_id == first_writer
            else r
            for r in run.spans
        ),
    )
    assert stale_commits(damaged) == stale_commits(run)
    result = analyze_software(damaged)
    assert result["full"]["stale_locations"]["fn"] == 1
