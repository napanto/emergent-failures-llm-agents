# Main concurrent-workload study

## Question and primary estimate

How much does forced overlap reduce the final task-test pass fraction relative
to serialized access, and do observed value changes identify the corresponding
stale accepted writes? The primary estimate is **overlap minus serial final
task fraction at four workers**. The two-worker comparison, revalidation,
disjoint access and same-value refresh are secondary diagnostic contrasts.

The operational reference follows the read/intervening-write/accepted-commit
distinction in `khan2026concurrency`; repair and legitimate contention are kept
separate following `lyu2026coagent`. Task-test correctness, lost committed
artifacts, repeated task choices and structural stale writes are separate
outcomes. A structural witness does not itself demonstrate semantic harm.

## Prospective cohort

The design retains the pilot's generator, controller, access conditions,
inference settings, output cap and operation-selection contract. The cohort
is the first fifty eligible integer seeds starting at 12. A seed is eligible
only if its board requirements are distinct from seeds 0-11 and every already
selected main board at **both** worker counts, 2 and 4. Identity sorts pairs
of task ID and requirement, excluding the case ID and display order. Selection
uses no model outputs or scores. The manifest stores the exact selected seeds,
requirements and withheld test examples before collection.

These are new board combinations within the same small procedural family.
Individual offset/filter requirements and task grammar are shared with the
pilot. This is not general software-engineering performance or generalization
to new program families. Fifty distinct boards provide more independent
blocks than the twelve-board feasibility pilot, without treating writes as
independent samples. The sample size is fixed for estimation, not selected
through a significance test or justified by a retrospective power calculation.

Fifty seeds x two worker counts x five conditions produce **500 primary
trajectories**. Conditions stay together on one unit. Alternating allocation
by selected-seed index and worker count assigns fifty blocks and 250 primary
trajectories to each GB10 workstation. Within each block, the existing seeded
condition permutation is retained. The two worker-count levels share board
seeds and are not independent cohorts. More workers also mean a larger board;
within-count comparisons are therefore the primary unit of interpretation.

The first selected seed's serial condition is repeated freshly on each unit
at each worker count: four additional quality trajectories. The serving
configuration remains single-slot with queued concurrent application calls,
temperature zero, model seed 42 and a 1,024-token output cap. Every recording
call is fresh; conditions do not reuse a control prefix. Passing four fresh
checks does not prove fresh-output determinism for every board.

## References and inference

The pilot's independent inner-store receipts, accepted-proposal references,
withheld task tests, full observation view, five signal-removal views,
version-change proxy and standard-memory ordering baseline are retained.
Removing digests yields unassessed value comparisons; it is not a negative
stale-value prediction. A standard tracer carrying equivalent value evidence
could support the same predicate.

The main analysis uses 10,000 paired bootstrap resamples of whole board seeds,
with random seed 20260915. Each draw retains both worker counts and every
condition. Report the primary difference with its 95% percentile interval;
report secondary differences descriptively, without treating their individual
intervals as family-wise hypothesis tests. The uncertainty method follows
`efron1979bootstrap`. Degenerate intervals do not establish zero population
error; small-sample boundary proportions require care (`brown2001interval`).

Task outcomes receive board-cluster intervals. Detector tables report pooled
correct, false and missed locations, assessed and unassessed writes, and
read-from edges. Those location counts are descriptive; edges and writes are
not independent experimental trials. The deliberately imposed access patterns
do not estimate natural failure prevalence. All valid/invalid proposals,
failures, lost work and zero-effect conditions remain in the analysis.

## Release and reproduction

The protocol and source snapshot precede any main inference. Collection starts
after the complete pilot has passed network-disabled reproduction and fresh
same-unit/cross-unit checks, with no backend failures. A pilot failure requires
explicit inspection; no automatic replacement of its observations occurs.
The controller is not retuned using main outcomes, and the sample is not
stopped early for apparent success or significance.

The main implementation also replays all 124 pilot trajectories through its
own dependency snapshot before recording, checking the same requests, effects,
graph relations and scores without issuing inference. This compatibility check
can be run separately with `--validate-pilot --pilot-root /path/to/pilot`
inside a network-disabled namespace. Its evidence includes the unchanged
journal count and hashes of the original pilot validation and manifest.

```sh
uv run python -m evaluation.software_main --prepare-only --main-root /path/to/w1
uv run python -m evaluation.software_main --record --main-root /path/to/w1 --pilot-root /path/to/pilot
uv run python -m evaluation.software_main
```

The same resource lock excludes W1, pilot and main collectors. Source and
endpoint properties are checked before and after recording. An incomplete
concurrent attempt remains archived and cannot be automatically repeated
without its final schedule. Replay uses worker-specific recordings and each
run's recorded seam order; requests, effects, graph relations and scores must
match exactly. Original timings remain archived and are not regenerated.

Artifacts and captured sources reside under `artifacts/e002/main-v1/`.
Generated results under `results/main-v1/` preserve all public measurement
rows in bounded shards, the complete grouped analysis and fresh checks.
