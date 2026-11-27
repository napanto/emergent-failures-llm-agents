"""Structural detectors over the causal graph.

Cheap, content-free checks that flag episodes for the judge and that the
experiments score against injected ground truth: circular delegation (a
chain of delegations that returns to an agent already on it) and claim
provenance (which write of a memory key the content of an event came from)
and replica conflict (one claim identifier published in more than one
version, with the agents that held each version apart from those that
relayed it). Stale-generation checks use explicit observed read/write windows and retain
missing-evidence assessments. Temporal monitoring uses explicit finite
response/rate contracts and trusted source progress; pending evidence is
distinct from a violated deadline or completed-attempt rate bound.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from emersight.detect.cycles import circular_delegation, delegation_chains
from emersight.detect.findings import Finding
from emersight.detect.notices import ConflictNotice, NoticeVersion, conflict_notices
from emersight.detect.provenance import claim_origin
from emersight.detect.replica import ClaimVersion, claim_versions, replica_conflicts
from emersight.detect.stale import MemoryOperation, StaleAssessment, stale_generation
from emersight.detect.temporal import (
    CompletionRate,
    ResponseObligation,
    TemporalAssessment,
    TemporalMonitor,
)

if TYPE_CHECKING:
    from emersight.graph import CausalGraph

__all__ = [
    "ClaimVersion",
    "CompletionRate",
    "ConflictNotice",
    "Finding",
    "MemoryOperation",
    "NoticeVersion",
    "ResponseObligation",
    "StaleAssessment",
    "TemporalAssessment",
    "TemporalMonitor",
    "circular_delegation",
    "claim_origin",
    "claim_versions",
    "conflict_notices",
    "delegation_chains",
    "replica_conflicts",
    "run_all",
    "stale_generation",
]


def run_all(graph: CausalGraph) -> list[Finding]:
    """Run every detector that needs no target.

    Args:
        graph: The causal graph of one run.

    Returns:
        The findings of all such detectors, in detector order.
    """
    return [*circular_delegation(graph), *replica_conflicts(graph)]
