"""Payload-free conflict notices derived from recorded claim provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from emersight.detect.replica import claim_versions

if TYPE_CHECKING:
    from emersight.graph import CausalGraph


@dataclass(frozen=True)
class NoticeVersion:
    """A version digest and counts of distinct originators and relayers.

    Originators are the ``holders`` returned by :func:`claim_versions`.
    Counts describe recorded exposure, not truth or independent knowledge.
    """

    digest: str
    originators: int
    relayers: int


@dataclass(frozen=True)
class ConflictNotice:
    """The versions of one conflicting claim, ordered by first publication."""

    claim: str
    versions: tuple[NoticeVersion, ...]


def conflict_notices(graph: CausalGraph, *, until_ns: int | None = None) -> list[ConflictNotice]:
    """Describe conflicts without choosing a version or accessing sentence text.

    Args:
        graph: Recorded publications and reads of one run. The caller chooses
            the observed publication surface, for example public messages
            without private draft writes.
        until_ns: Exclusive start-time cutoff for recorded evidence. Later
            publications cannot change either a conflict or its counts.

    Returns:
        One notice per claim with at least two versions, ordered by the first
        conflict time and then claim identifier. Versions are ordered by first
        publication time and then digest, including when timestamps tie.
    """
    ordered: list[tuple[int, str, ConflictNotice]] = []
    for claim, versions in claim_versions(graph, until_ns=until_ns).items():
        if len(versions) < 2:
            continue
        notice = ConflictNotice(
            claim,
            tuple(NoticeVersion(v.digest, len(v.holders), len(v.relayers)) for v in versions),
        )
        ordered.append((versions[1].first_ns, claim, notice))
    return [notice for _, _, notice in sorted(ordered, key=lambda item: (item[0], item[1]))]
