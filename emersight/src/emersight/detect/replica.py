"""Conflicting versions of one claim across the agents that publish it."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from emersight.detect.findings import Finding
from emersight.model import Attr, SpanKind, SpanRecord

if TYPE_CHECKING:
    from emersight.graph import CausalGraph

DETECTOR = "replica_conflict"
PUBLISHING_KINDS = frozenset({SpanKind.AGENT_MESSAGE, SpanKind.MEMORY_WRITE})


@dataclass(frozen=True)
class ClaimVersion:
    """One stated content of a claim and the agents that published it.

    ``holders`` published the version without a recorded read of another
    agent's publication of it before their first publication; ``relayers``
    have such a read. Both come from the trace alone: a read is linked to a
    publication by its causal parent or by its digest, never by the payload.
    """

    claim: str
    digest: str
    first_ns: int
    publications: tuple[str, ...]
    holders: tuple[str, ...]
    relayers: tuple[str, ...]


def claims_of(record: SpanRecord) -> list[tuple[str, str]]:
    """Return the (identifier, digest) pairs a span carries, in order.

    Args:
        record: A span.

    Returns:
        The claims declared by the span's claim attributes; empty when the
        span carries none or the two lists differ in length.
    """
    ids = record.attributes.get(Attr.CLAIM_IDS)
    digests = record.attributes.get(Attr.CLAIM_DIGESTS)
    if not isinstance(ids, list) or not isinstance(digests, list) or len(ids) != len(digests):
        return []
    return [(str(i), str(d)) for i, d in zip(ids, digests, strict=True)]


def claim_versions(
    graph: CausalGraph, *, until_ns: int | None = None
) -> dict[str, list[ClaimVersion]]:
    """Group the published versions of every claim with their holders and relayers.

    Args:
        graph: The causal graph of one run.
        until_ns: Exclusive start-time cutoff; ``None`` uses all records.

    Returns:
        For every claim identifier, its versions in order of first
        publication. Claim-bearing ``agent.verify`` notices expose versions
        to readers but are not counted as publications or originators.
    """
    publications: dict[tuple[str, str], list[SpanRecord]] = defaultdict(list)
    exposures: dict[tuple[str, str], list[SpanRecord]] = defaultdict(list)
    observed = [r for r in graph.spans() if until_ns is None or r.start_ns < until_ns]
    for record in observed:
        if record.kind in PUBLISHING_KINDS:
            for claim, content in claims_of(record):
                publications[(claim, content)].append(record)
                exposures[(claim, content)].append(record)
        elif record.kind == SpanKind.AGENT_VERIFY:
            for claim, content in claims_of(record):
                exposures[(claim, content)].append(record)
    reads: dict[str, list[SpanRecord]] = defaultdict(list)
    for record in observed:
        if record.kind == SpanKind.MEMORY_READ and record.agent_id is not None:
            reads[record.agent_id].append(record)
    versions: dict[str, list[ClaimVersion]] = defaultdict(list)
    for (claim, content), records in publications.items():
        records.sort(key=lambda r: (r.start_ns, r.span_id))
        first: dict[str, SpanRecord] = {}
        for record in records:
            if record.agent_id is not None and record.agent_id not in first:
                first[record.agent_id] = record
        holders: list[str] = []
        relayers: list[str] = []
        for agent, publication in first.items():
            earlier = [
                r
                for r in exposures[(claim, content)]
                if r.start_ns < publication.start_ns and r.agent_id != agent
            ]
            if _read_before(reads[agent], earlier, publication.start_ns):
                relayers.append(agent)
            else:
                holders.append(agent)
        versions[claim].append(
            ClaimVersion(
                claim=claim,
                digest=content,
                first_ns=records[0].start_ns,
                publications=tuple(r.span_id for r in records),
                holders=tuple(holders),
                relayers=tuple(relayers),
            )
        )
    return {
        claim: sorted(found, key=lambda v: (v.first_ns, v.digest))
        for claim, found in versions.items()
    }


def _read_before(reads: list[SpanRecord], sources: list[SpanRecord], before: int) -> bool:
    ids = {r.span_id: r.start_ns for r in sources}
    digests: dict[str, int] = {}
    for source in sources:
        value = source.attributes.get(Attr.DIGEST)
        if isinstance(value, str):
            digests[value] = min(digests.get(value, source.start_ns), source.start_ns)
    for read in reads:
        if read.start_ns >= before:
            continue
        if read.causal_parent in ids and ids[read.causal_parent] < read.start_ns:
            return True
        value = read.attributes.get(Attr.DIGEST)
        if isinstance(value, str) and value in digests and digests[value] < read.start_ns:
            return True
    return False


def replica_conflicts(graph: CausalGraph) -> list[Finding]:
    """Flag every claim published in more than one version.

    Args:
        graph: The causal graph of one run.

    Returns:
        One finding per conflicting claim, in order of first conflict, naming
        the agents of every version and the publications as evidence; the
        details list the digests and, per version, the holders and the
        relayers as ``digest:agent``.
    """
    ordered: list[tuple[int, str, Finding]] = []
    for claim, versions in claim_versions(graph).items():
        if len(versions) < 2:
            continue
        conflict_ns = versions[1].first_ns
        agents = tuple(dict.fromkeys(a for v in versions for a in (*v.holders, *v.relayers)))
        finding = Finding(
            detector=DETECTOR,
            pathology="conflicting_claim_versions",
            agents=agents,
            spans=tuple(s for v in versions for s in v.publications),
            summary=(
                f"claim {claim} published in {len(versions)} versions; "
                f"the second version appeared at {conflict_ns} ns"
            ),
            details={
                "claim": claim,
                "versions": len(versions),
                "first_conflict_ns": conflict_ns,
                "digests": [v.digest for v in versions],
                "holders": [f"{v.digest}:{a}" for v in versions for a in v.holders],
                "relayers": [f"{v.digest}:{a}" for v in versions for a in v.relayers],
            },
        )
        ordered.append((conflict_ns, claim, finding))
    return [f for _, _, f in sorted(ordered, key=lambda item: (item[0], item[1]))]
