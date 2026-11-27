# Concurrent software-team pilot

The separate [main-study protocol](main-study.md) specifies a prospective
cohort of fifty distinct new board combinations and 500 primary trajectories.
It retains this pilot's application contract and requires its completed
reproduction and fresh-quality evidence before main recording.

This prospective pilot evaluates the bounded task-board workload documented
in `workloads/software.md`. It tests whether observed memory values and
logical order recover independently recorded stale accepted writes, while
keeping final task correctness and lost work separate. The reference follows
the read/intervening-write/commit distinction in `khan2026concurrency`;
revalidation and legitimate contention controls follow the distinctions
discussed in `lyu2026coagent`. No semantic judge supplies the reference labels.

## Fixed development grid

Twelve procedural board seeds (0-11), two worker counts (2 and 4), and all
five access conditions produce **120 primary trajectories**. Each
worker-count/condition cell has twelve seeds. The schedule seed equals the
board seed. Conditions stay together on one unit; alternating assignment
gives each GB10 workstation twelve blocks and sixty primary trajectories.
Condition order is randomized reproducibly within each board/worker-count
block, independently of observed outcomes.
The worker-count levels reuse board seeds and are not independent task samples.
Board size grows with worker count; comparisons across counts also change
task load. Primary condition contrasts are made within each worker count.

| Condition | Access pattern |
|---|---|
| `serial` | Serialize each worker's read, proposal and write |
| `overlap` | All workers read and propose before any worker writes |
| `revalidate` | Start with overlap; reread at a serialized commit boundary and replace a proposal if its snapshot changed |
| `disjoint` | Concurrent workers use separate boards and assigned tasks |
| `same_value_refresh` | Start with overlap; another node rewrites an identical board before worker commits |

Every model call is fresh during recording. Access-pattern intervention
starts before worker reads, so control-prefix reuse is not justified. Each
worker has its own immutable journal namespace and makes one proposal, with
at most one replacement under revalidation. Inference retains the approved
single-slot configuration, seed 42 and 1,024 output-token cap. Application
concurrency queues requests; it does not imply simultaneous GPU decoding.

For each worker count, board zero's serial control is repeated freshly on
its original and alternate units: four additional quality trajectories.
These checks are not independent additions to the twelve-board cohort.
Source files, case requirements, withheld examples and backend evidence are
frozen before collection. This is a development pilot, not the main W2 study.

## References, observations and outcomes

Actual inner-store receipts and accepted application proposals establish
reference read-from edges and stale-write locations. Predictions receive
observed spans; operation selection uses the latest validated reads before
the worker's single accepted write. This is an explicit application contract,
not a general rule for interpreting arbitrary agent turns.

Compare full observations with removal of digests, memory, causal links,
messages and model-call spans. A version-change proxy omits the value-equality
test; its same-value false positives remain results. The standard-memory
ordering view is retained for read-from reconstruction. The currently emitted
standard fields do not contain value comparisons, so that view is unassessed
for the exact stale-value predicate. Equivalent captured raw values could
provide that information; this does not establish a representational limit
of generic tracing. Read-from fidelity does not establish complete causal
capture of a framework fan-in.

Report true, false and missed write locations and read-from edges, assessed
and unassessed writes, accepted commits, lost committed artifacts, duplicate
task commits, invalid proposals, calls and final task-test pass fraction.
Reference outputs are calculated independently of the artifact interpreter.
Passing the finite tests is benchmark correctness, not proof for all inputs.

Uncertainty uses 10,000 paired resamples of whole board seeds within each
worker-count comparison. Report condition-minus-serial differences and 95%
percentile intervals. The primary task contrast is overlap versus serial
for final task fraction; other conditions and operational counts are
development diagnostics. Do not count writes or repeated worker-count levels
as independent tasks or interpret degenerate intervals as population perfection.
Deliberately imposed access patterns do not estimate natural failure prevalence.

## Recording and replay

```sh
uv run python -m evaluation.software_pilot --prepare-only --main-root /path/to/main/compendium
uv run python -m evaluation.software_pilot --record --main-root /path/to/main/compendium
uv run python -m evaluation.software_pilot
```

Recording acquires the original W1 collection lock and requires its successful
terminal publication before contacting the endpoints. It also rejects busy
slots and verifies the frozen serving properties. The pilot owns both units
until its fresh checks finish. An unhealthy endpoint stops further collection.
Backend failures remain in completed attempted trajectories and stop subsequent
collection; calls are never silently repeated. After infrastructure recovery,
completed failed trajectories stay in the grid and collection can resume at
the next unrecorded condition. An incomplete concurrent run
without its final recorded schedule is retained and rejected for automatic
rerun, because selecting a new interleaving could change its meaning.

Replay requires all original responses and each run's schedule. It compares
every request, application effect, independent receipt, score and graph relation.
Graph identities use seam operation IDs and actor-local event order instead
of concurrent activation-start timestamps. Original spans and physical timings
remain archived. Generated result files must reproduce byte-for-byte.
Archives live under `artifacts/e002/pilot-v1/`; compact per-unit results,
the grouped summary and fresh checks are generated under `results/pilot-v1/`.
