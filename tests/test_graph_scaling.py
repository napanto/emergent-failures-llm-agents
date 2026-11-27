"""Generated graph targets and separation of measurement from reference checks."""

from dataclasses import replace

import pytest
from emersight.graph import CausalGraph
from emersight.model import Attr, SpanKind
from evaluation.graph_fixture import generate
from evaluation.graph_scaling import METHODS, analyze, summarize, verify


@pytest.mark.parametrize("seed", range(12))
def test_every_view_reconstructs_its_declared_relationships(seed: int) -> None:
    fixture = generate(20, seed)
    assert len(fixture.records) == 101
    assert len(fixture.control_edges) == 19
    assert fixture == generate(20, seed)
    for method in METHODS:
        row, graph = analyze(fixture, method)
        verify(fixture, method, graph, row)
        assert row["retained_spans"] == (81 if method == "genai_memory_ordering" else 101)
        assert row["graph_wall_ns"] > 0
        assert row["graph_cpu_ns"] > 0


def test_corrupted_versions_do_not_rewrite_the_generator_reference() -> None:
    fixture = generate(20, 1)
    damaged = tuple(
        r.model_copy(update={"attributes": {**r.attributes, Attr.MEMORY_VERSION: 999}})
        if r.kind == SpanKind.MEMORY_READ
        else r
        for r in fixture.records
    )
    altered = replace(fixture, records=damaged)
    graph = CausalGraph(altered.records, infer_missing_causes=True)
    with pytest.raises(ValueError, match="reference read-from"):
        verify(altered, "full", graph, {"cycle_findings": 1})
    assert altered.data_edges == fixture.data_edges


def test_scaling_summary_retains_paired_seed_differences_and_rejects_missing_memory() -> None:
    rows = []
    memory = []
    for seed in range(12):
        for index, method in enumerate(METHODS):
            for repetition in range(3):
                base = 100 + seed + index * 20
                row = {
                    "seed": seed,
                    "turns": 20,
                    "method": method,
                    "repetition": repetition,
                    "source_spans": 101,
                    "retained_spans": 101,
                    "graph_edges": 120,
                    "cycle_findings": 1,
                    "provenance_nodes": 80,
                }
                row.update(
                    {
                        stage + clock + "_ns": base
                        for stage in ("view_", "graph_", "cycle_", "provenance_")
                        for clock in ("wall", "cpu")
                    }
                )
                row.update(preparation_and_graph_wall_ns=base * 2, summed_analysis_wall_ns=base * 4)
                rows.append(row)
            memory.append(
                {"seed": seed, "turns": 20, "method": method, "peak_traced_bytes": 1000 + seed}
            )
    result = summarize(rows, memory)
    comparison = next(
        c
        for c in result["paired_cost_comparisons"]
        if c["method"] == "without_causal" and c["metric"] == "graph_wall_ns"
    )
    assert comparison["difference"] == 20
    assert comparison["difference_ci"] == [20, 20]
    with pytest.raises(ValueError, match="memory grid"):
        summarize(rows, memory[:-1])
