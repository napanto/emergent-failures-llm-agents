"""Circular delegation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from emersight.detect.findings import Finding
from emersight.model import SpanKind

if TYPE_CHECKING:
    from emersight.graph import CausalGraph
    from emersight.model import SpanRecord

DETECTOR = "circular_delegation"


def delegation_chains(graph: CausalGraph) -> list[list[SpanRecord]]:
    """Maximal chains of turns linked by delegation.

    A turn continues the chain of the turn that delegated to it: its cause
    is a delegate span and that span belongs to the previous turn. A plain
    message or a verdict ends a chain, because the agent that receives it
    was not handed a task.

    Args:
        graph: The causal graph of one run.

    Returns:
        One list of turns per maximal chain, from the first delegator on,
        ordered by the start of their last turn.
    """
    previous: dict[str, str] = {}
    for turn in graph.spans(SpanKind.AGENT_TURN):
        cause = graph.cause(turn.span_id)
        if cause is None or cause.kind is not SpanKind.AGENT_DELEGATE:
            continue
        delegator = graph.turn_of(cause.span_id)
        if delegator is not None:
            previous[turn.span_id] = delegator.span_id
    continued = set(previous.values())
    chains: list[list[SpanRecord]] = []
    for turn in graph.spans(SpanKind.AGENT_TURN):
        if turn.span_id in continued or turn.span_id not in previous:
            continue
        chain = [turn]
        while chain[-1].span_id in previous:
            chain.append(graph.records[previous[chain[-1].span_id]])
        chains.append(chain[::-1])
    return chains


def circular_delegation(graph: CausalGraph, *, min_length: int = 2) -> list[Finding]:
    """Flag delegation chains that come back to an agent already on them.

    Args:
        graph: The causal graph of one run.
        min_length: Shortest cycle to report, in agents; the default reports
            an agent that delegates to another which delegates straight back.

    Returns:
        One finding per chain that contains a cycle, with the agents of the
        cycle in order, the turns of the whole chain as evidence, and the
        number of times the cycle recurs consecutively.
    """
    findings: list[Finding] = []
    for chain in delegation_chains(graph):
        agents = [t.agent_id or "" for t in chain]
        first: dict[str, int] = {}
        start = end = -1
        for index, agent in enumerate(agents):
            if agent in first and index - first[agent] >= min_length:
                start, end = first[agent], index
                break
            first.setdefault(agent, index)
        if start < 0:
            continue
        cycle = agents[start:end]
        repeats = 0
        position = start
        while agents[position : position + len(cycle)] == cycle:
            repeats += 1
            position += len(cycle)
        findings.append(
            Finding(
                detector=DETECTOR,
                pathology="circular_delegation",
                agents=tuple(cycle),
                spans=tuple(t.span_id for t in chain),
                summary=(
                    f"{' -> '.join([*cycle, cycle[0]])} delegated in a cycle "
                    f"{repeats} time(s) over {len(chain)} turns"
                ),
                details={"repeats": repeats, "chain_length": len(chain)},
            )
        )
    return findings
