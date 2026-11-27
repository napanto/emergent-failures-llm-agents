"""Independent operational and task references for the concurrent workload."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from emersight.model import Attr, SpanKind
from workloads.software import SoftwareRun
from workloads.software_tasks import Artifact, SoftwareReference, execute


def align_memory(run: SoftwareRun) -> dict[int, str]:
    """Match effects by actor-local order and key, without reading traced versions.

    Memory operations of different workers may overlap. Sorting the whole
    trace by span start is therefore not an independent event identity.
    Each application actor has only one live activation in this workload.
    """
    spans = defaultdict(list)
    for record in run.spans:
        if record.kind in {SpanKind.MEMORY_READ, SpanKind.MEMORY_WRITE}:
            spans[record.agent_id].append(record)
    for group in spans.values():
        group.sort(key=lambda record: (record.start_ns, record.end_ns))
    offsets: Counter[str | None] = Counter()
    aligned = {}
    for event in run.memory:
        index = offsets[event.agent]
        if index >= len(spans[event.agent]):
            raise ValueError("an independent memory effect has no observed operation")
        record = spans[event.agent][index]
        kind = SpanKind.MEMORY_READ if event.access == "read" else SpanKind.MEMORY_WRITE
        if record.kind != kind or record.attributes.get(Attr.MEMORY_KEY) != event.key:
            raise ValueError("memory operation identity differs from independent effects")
        aligned[event.index] = record.span_id
        offsets[event.agent] += 1
    if len(aligned) != sum(map(len, spans.values())):
        raise ValueError("an observed operation has no independent memory effect")
    return aligned


def read_from_edges(run: SoftwareRun) -> set[tuple[str, str]]:
    """Read reference writers exclusively from the inner store's receipts."""
    aligned = align_memory(run)
    return {
        (aligned[event.read_from], aligned[event.index])
        for event in run.memory
        if event.read_from is not None
    }


def stale_commits(run: SoftwareRun) -> list[dict[str, Any]]:
    """Find committed proposals using a value superseded by another actor.

    Only the snapshot used for the accepted proposal belongs to its operation.
    A discarded proposal followed by revalidation is not a committed stale
    generation. This is a structural reference, not a semantic-harm label.
    """
    result = []
    for commit in run.commits:
        read, write = run.memory[commit.read], run.memory[commit.write]
        if (
            read.access != "read"
            or write.access != "write"
            or read.agent != commit.actor
            or write.agent != commit.actor
            or read.index >= write.index
        ):
            raise ValueError("a commit does not identify its actual read and write")
        intervening = [
            event.index
            for event in run.memory[read.index + 1 : write.index]
            if event.access == "write"
            and event.agent != commit.actor
            and event.key == read.key
            and event.value != read.value
        ]
        if intervening:
            result.append(
                {
                    "actor": commit.actor,
                    "read": read.index,
                    "write": write.index,
                    "intervening": intervening,
                }
            )
    return result


def task_scores(run: SoftwareRun, reference: SoftwareReference) -> dict[str, Any]:
    """Evaluate actual final artifacts separately from work lost after a write."""
    retained = [
        artifact for board in run.final.values() for artifact in board["artifacts"].values()
    ]
    final_workers = {artifact["worker"] for artifact in retained}
    committed = [run.proposals[commit.actor][commit.proposal]["artifact"] for commit in run.commits]
    counts = Counter(artifact["task"] for artifact in committed)
    correct = set()
    for value in retained:
        artifact = Artifact.model_validate({"task": value["task"], "steps": value["steps"]})
        if artifact.task not in reference.examples:
            raise ValueError("final artifact has no task reference")
        if all(
            execute(artifact.steps, example.values) == example.expected
            for example in reference.examples[artifact.task]
        ):
            correct.add(artifact.task)
    return {
        "tasks": len(reference.examples),
        "correct_final_tasks": len(correct),
        "task_fraction": len(correct) / len(reference.examples),
        "all_tasks_correct": len(correct) == len(reference.examples),
        "accepted_commits": len(run.commits),
        "lost_commits": sum(commit.actor not in final_workers for commit in run.commits),
        "duplicate_task_commits": sum(count - 1 for count in counts.values()),
        "invalid_proposals": sum("error" in p for group in run.proposals.values() for p in group),
        "proposal_calls": sum(map(len, run.proposals.values())),
        "stale_commits": len(stale_commits(run)),
    }
