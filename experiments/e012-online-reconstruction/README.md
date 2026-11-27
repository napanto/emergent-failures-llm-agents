# Native online graph reconstruction

This study tests whether explicit interaction relations can be reconstructed
while native framework execution is still producing spans. It complements
batch graph scaling and temporal-contract evaluation. The input is the final
research-workflow development cohort: twelve question groups, four conditions
and the original recorded responses. LangGraph and synchronous AG2 Classic
0.14.0 execute their native scheduling and message paths.

## Fixed paired measurement

Each question/condition/framework cell runs with deferred graph construction
and with a synchronous incremental graph consumer. Three repetitions per arm
produce **576 measured native invocations**. There are twelve independent
question groups, not 576 independent tasks. The same strict response tape
verifies every requested input. Application/store effects, task scores and
canonical final graph topology are compared with the original records.

The process uses logical CPU 31. One unmeasured control invocation warms each
framework/arm before measurement. Garbage collection precedes every measured
invocation. Arm order is shuffled reproducibly within each repetition using
seed 12012; cases and conditions retain their frozen cohort order. Every
failure remains a result. The fixed grid and source precede timing collection.

The primary cost endpoint is time until the application result and queryable
graph are ready. Also report application invocation time and final graph
materialization separately. Deferred analysis constructs a graph after the
application returns. Online analysis updates graph relations inside actual
finished-span callbacks and materializes an independent query view at the end.
The measured callback includes projection, admission and diagnostic bookkeeping.
The source response tape is in memory before timing; model latency is absent.
These measurements are not a claim about live inference slowdown.

## Reconstruction and independent references

The incremental builder supports containment, explicit control/communication
links and versioned read-from edges. It defers relationships whose declared
endpoints have not arrived. It does not guess an alternative cause when an
explicit referenced span is missing. One trace, identifiable events, acyclic
native containment and one write per key/version are input requirements.
Missing reference metadata is distinct from an unresolved delivered prefix.
The builder retains input history; no bounded-memory claim is made.

For repetition zero in every online cell, verify every observed prefix
against strict batch reconstruction of the same available records. Independently
align actual memory receipts with the completed spans by operation kind, actor
and key, without using traced versions to construct reference writers. Score
reference edges whose two endpoints are available; track unresolved references
separately. A missing future endpoint is not a false negative about the complete
execution. Count incorrect edge-prefix occurrences descriptively, without
treating repeated prefixes as independent statistical trials.

An additional deterministic delivery permutation delays each actor's stream
by a seeded multiple of the recorded trace duration. It preserves per-source
event order and event timestamps while allowing children, consumers or reads
to precede their referenced parents, causes or writers at the receiver. This
is an observation-order stress check, not a measured network-delay experiment.
The explicit-source versus arrival-order distinction follows
`leucker2020asynchronous`; graph portability uses the native conversation
interfaces discussed in `wu2023autogen`.

Prediction inputs exclude intervention labels and replay-cache annotations.
The live consumer receives spans only, not the business ledger or condition.
Reference checks and prefix reconstruction checks occur outside timing.
Callback failures are explicitly retained because SDK exporter wrappers may
catch exceptions. Parent completion does not itself establish delivery of all
descendant records. Relationships available before the final span demonstrate
online availability, not predictive warning before task harm.

## Uncertainty and reproduction

Means and online-minus-deferred effects use 10,000 resamples of whole question
groups with seed 12014, retaining conditions, arms and repetitions
(`efron1979bootstrap`). Complete-question conformance also has a Wilson
precision reference (`brown2001interval`). The cohort is fixed development
material, and conditions/repetitions do not enlarge its independent sample.
Background host activity remains a timing limitation. Native conformance
does not establish general framework equivalence or fresh model accuracy.

```sh
uv run python -m evaluation.online_study --source-root /path/to/recorded-compendium --prepare-only
uv run python -m evaluation.online_study --source-root /path/to/recorded-compendium --record
uv run python -m evaluation.online_study --source-root /path/to/recorded-compendium
```

Recording uses the existing responses and never contacts an inference service.
The final command replays graph analysis from the stored native observations
and independent receipts, retaining original physical timing values. It checks
every saved prefix result and reproduces generated summaries. Source files,
execution records and ingestion histories live under
`artifacts/e012-online-reconstruction/`; generated tables live under `results/`.
Incomplete measurement directories are retained and rejected for automatic
repetition. Each original source journal is opened read-only.
