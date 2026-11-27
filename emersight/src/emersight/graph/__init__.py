"""Causal interaction graph.

Builds, from a span stream, a directed graph whose nodes are events and whose
edges are of four kinds: containment (an activation and what it did), control
(who delegated to whom), communication (who sent what to whom) and data (who
read what someone else wrote, linked through memory key and version). The
graph answers the questions the detectors ask: what caused a turn, what an
event's content came from, how agents relate.
"""

from emersight.graph.causal import MESSAGE_KINDS, CausalGraph, EdgeKind
from emersight.graph.incremental import IncrementalGraph

__all__ = ["MESSAGE_KINDS", "CausalGraph", "EdgeKind", "IncrementalGraph"]
