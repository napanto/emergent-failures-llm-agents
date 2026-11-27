# Graph-analysis scalability

This study measures physical analysis cost on regenerable interaction traces,
separating preparation of observation views, graph reconstruction and queries.
It complements e007's workload-invocation measurements. The distinction
between instrumentation and analysis cost follows `sigelman2010dapper` and
`mace2015pivot`; no inference or remote tracing backend is timed here.

## Fixed input family and grid

Each generated trace contains four actors and eight shared keys. A serialized
turn reads a seeded key, represents one model operation, increments the value
and delegates to the next actor. There are five spans per turn and one root.
Input arrival follows completion order, including children before their
enclosing turns. Synthetic timestamps specify ordering and are not measured
inference latencies. These are generated traces, not recorded LLM executions.

The fixed sizes are 20, 200, 2,000 and 20,000 turns: **101, 1,001, 10,001 and
100,001 source spans**. Twelve seeds vary key access. Three views, three timed
repetitions and a separate memory pass per seed/size/view give **432 timed
invocations and 144 memory passes**. Size and view order are randomized within
seed. A small complete warmup pass precedes measurement. Inputs are regenerated
from the source and configuration, with their exact content hashes retained.

| View | Retained information |
|---|---|
| `full` | All emitted metadata, including explicit causal parents and memory versions |
| `without_causal` | Message spans remain, but explicit links, recipient IDs and control-target attributes are removed; ordering reconstructs causes |
| `genai_memory_ordering` | The specified standard GenAI view omits custom message spans, versions and digests; ordering reconstructs read-from edges |

All views must reconstruct exactly the same independent read-from target.
Full and causal-link-removed views must also recover the generated control
edges. The standard-memory view has no message-control target in its retained
stream; its missing cycles and smaller provenance closure are information
differences, not evidence of faster equivalent queries. The trace family is
serialized and does not establish ordering fidelity under distributed clocks.

The ordering implementations use indexed event sweeps. Exhaustive reference
tests preserve recipient preference and boundary tie behavior; all 144
completed W1 development trajectories retain their original graph scores.
The study does not compare an indexed method with an avoidable full-history
scan in the competing reconstruction.

## Measurements and uncertainty

One declared logical CPU is used. Garbage collection runs before each
invocation; normal automatic collection remains enabled while timing.
Wall and process-CPU clocks measure view preparation, graph construction
(including ordering reconstruction), circular-delegation checking and one
provenance query separately. Reference verification occurs outside those
windows. Each result retains source/retained span counts, graph edges,
cycle findings and provenance-closure size.

Memory is measured in an additional untimed pass with `tracemalloc`. Its
peak covers new Python allocations during view preparation and analysis;
the generated input and reference checks are outside the traced window.
It is not total process RSS, native allocation accounting or disk storage.
Timings from memory-instrumented passes do not enter the timing analysis.

Report arithmetic means and 95% percentile intervals from 10,000 bootstrap
resamples of whole generator-seed blocks. Repetitions are averaged within
seed. Paired cost differences and ratios use full observations as reference,
for graph construction alone, preparation plus construction, and the sum of
all four measured stages. Differences in retained information accompany those
cost comparisons; they are not unconditional speedup claims.
The twelve seeds are not independent model generations or real-world
tasks. The resulting curves characterize this trace family, implementation
and host. Background activity, allocation behavior and the differing amount
of retained information remain limitations.

```sh
uv run python -m evaluation.graph_scaling --cpu CPU_NUMBER
```

The command freezes source and environment evidence, preserves raw timings
under `artifacts/e008-graph-scaling/`, and writes generated result tables under
`results/`. Existing measurement namespaces are never silently replaced.
