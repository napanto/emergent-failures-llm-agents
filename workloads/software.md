# Concurrent software task board

W2 is a bounded LangGraph application in `software.py`. Two to four workers
read a shared task board, propose declarative integer-list programs and write
the updated artifact map. A coordinator initializes the board and an inspector
records its final state. Model backends are supplied per application worker;
the workload does not choose an endpoint or dispatch inference by itself.

`software_tasks.py` generates natural-language offset/filter requirements and
separate withheld examples. Accepted artifacts use a finite interpreter with
at most four operations; arbitrary program text is never executed. Reference
outputs are calculated independently of that interpreter. Passing the finite
examples establishes benchmark correctness, not correctness on all inputs or
general software-engineering ability.

## Development conditions

| Condition | Read and commit order | Purpose |
|---|---|---|
| `serial` | Each worker reads, proposes and writes before the next worker reads | Reference behavior without overlapping operations |
| `overlap` | All workers read before any proposes; all propose before the first write | Deliberately expose stale snapshot writes and lost artifacts |
| `revalidate` | Same initial overlap, then serialize commit phases and reread the board; generate a replacement proposal when its value changed | Measure explicit repair and its extra calls |
| `disjoint` | Overlapping phases on separate per-worker boards and assigned tasks | Legitimate concurrent activity without shared-key contention |
| `same_value_refresh` | Initial overlap plus a separate refresher that rewrites the unchanged board before workers commit | Expose false positives from treating every newer version as a changed value |

A seeded worker permutation determines read and commit priority. Barriers
and phase admission control the application schedule without latency sleeps.
The recording scheduler also captures model issuance and completion order.
Concurrent application activations are compatible with queued requests to a
single-slot inference service; the workload makes no inference-throughput
speedup claim. Each worker makes one proposal, with at most one replacement
under revalidation. Invalid proposals and model-call failures remain in the
attempt accounting and reach synchronization boundaries.

These conditions deliberately manipulate access patterns. Their diagnostic
failure frequencies are not estimates of naturally occurring concurrency
failures. No main W2 experiment or inferential sample-size claim is established
by these development controls.

## Independent references and replay

The inner store holds its own mutex, value history, versions and read-from
receipts. Application identity is bound to each node independently of tracing
labels. Accepted proposals identify their actual read and write receipts.
Scoring receives this history separately from observed spans. Cross-worker
memory edges are aligned by actor-local operation order and key, without
using traced versions or whole-trace timestamp ordering as reference identity.

The structural stale-generation reference requires an intervening write by
another actor to the read key, with a different value, before the accepted
proposal's write (`khan2026concurrency`, definition 1). Revalidation starts a
new proposal when necessary; discarded drafts are not classified as committed
stale generations. Identical-value rewrites are not positive witnesses.
Staleness, lost committed artifacts, duplicate task commits, final correctness,
invalid proposals and extra calls are distinct outcomes. A structural witness
does not establish semantic harm (`lyu2026coagent`). Abort cascades, external
tool-effect reordering and replicated split views are not implemented by this
workload.

The observation-only selector uses the latest read of each key before the
worker's single accepted write in an activation. It relies on this workload's
explicit snapshot-validation contract; a later read in an arbitrary
application does not necessarily replace an earlier premise. The selector
receives neither condition labels, seeded priority nor independent receipts.
The exact detector uses observed value digests and the common logical clock.
Missing evidence is reported as unassessed. A separate version-change proxy
deliberately omits the value comparison and is scored against the same
reference; it is not presented as an implementation of the exact predicate.
Read-from reconstruction also retains the standard-memory ordering baseline.

Replay requires the original model responses and full seam schedule. It
must reproduce all proposals, independent memory receipts, accepted commits
and final artifacts, and consume every scheduled event. The synchronous
execution contract permits one live activation per named worker.

Validation uses twelve seeds for all five conditions and a separate four-worker
replay under reversed completion delays. Corrupted trace versions leave the
independent edge references unchanged. Additional controls cover same-value
writes, invalid actions, transport failures and semantically wrong artifacts
without concurrency violations. These are executable correctness controls,
not measurements of a language model's performance.
