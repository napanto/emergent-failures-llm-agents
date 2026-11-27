# Matched observation overhead

This study measures physical execution cost for the same twelve completed W1
control trajectories from development pilot v3. The comparison separates
observation components, following the measurement distinctions in
`sigelman2010dapper` and `mace2015pivot`. It does not estimate live inference
slowdown or generalization to unseen applications.

## Frozen design

Each trajectory runs under four configurations:

- `disabled`: direct model, tool and store calls; no tracing adapters or
  scheduled seam operations. The application and independent effect ledger
  remain present.
- `uncollected`: the normal wrappers, digests and scheduler with a
  non-recording tracer, without span export or payload capture.
- `full`: the normal private tracer provider and synchronous in-memory
  span collection, with the original metadata, digests and scheduler.
- `full_payload`: full collection plus fresh payload capture, retaining
  normal within-run content deduplication.

There are twelve measurement seeds. Each seed randomizes the order of all
12-trajectory by four-configuration cells, with five executions per cell:
**2,880 measured invocations**. One complete warmup pass precedes measurement.
All invocations use the original trajectory's workload seed and a strict
in-memory response tape. Every requested body must match the original,
and all original calls must be consumed. Accepted actions, independent
store effects, termination and final output must match. Enabled wrappers
must also reproduce the seam schedule. Failures invalidate the collection;
partial raw measurements remain available and are never silently replaced.

The process is pinned to one declared logical CPU. Each measurement starts
after explicit garbage collection; normal automatic collection remains
enabled during the invocation. Physical wall and process-CPU clocks cover
the complete `run_task` call, including provider setup, graph compilation
and collector shutdown. Tape preparation, semantic checks and cleanup are
outside that window. Payload directories start empty for each invocation.

JSONL serialization, graph construction and temporal cycle detection are
measured separately after execution. Span bytes, payload bytes, span counts
and context switches are retained. These timings are neither historical
span durations nor measurements of every detector or a remote tracing backend.

## Analysis and interpretation

Report arithmetic mean wall/CPU times, paired differences from disabled
observation and ratios of mean times. Confidence intervals use 10,000 paired
bootstrap resamples of whole measurement-seed blocks, preserving all cases,
methods and repetitions. Repetitions and spans are not treated as independent
tasks. The intervals describe timing variation for these fixed development
trajectories on the recorded host, not corpus-level inference uncertainty.

Request checking and the independent effect ledger are common costs in every
configuration. Offline replay removes live inference latency and supply
jitter. A large offline ratio can therefore coexist with a small live
end-to-end effect; no live slowdown is inferred. Background host activity,
page caches and filesystem state remain possible sources of timing variation.
The source snapshot records affinity, processor, kernel, clocks, GC state and
load averages. Physical timings cannot be reproduced byte-for-byte; requests
and effects can.

From the compendium root, after source validation:

```sh
uv run python -m evaluation.overhead --source-root /path/to/source/compendium --cpu CPU_NUMBER
```

The source compendium supplies the completed pilot and audited corpus.
No model endpoint or API key is used. Immutable raw timings and source
snapshots go under `artifacts/e007-overhead/`; generated timings and analysis
go under `results/`. Per-configuration JSONL shards preserve each original
measurement line; the complete chronological stream remains in the archive.
