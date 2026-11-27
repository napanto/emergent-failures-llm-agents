# Finite temporal contracts

This study evaluates deadline and completed-attempt rate predicates while a
timed application is executing. It complements the recorded LLM workloads
with actual timed mailbox and tool operations through OpenTelemetry SDK
spans. It uses no inference service. The targets are finite operational
contracts, not semantic task responsibility, permanent deadlock or infinite
retry. Runtime-verification prefix semantics and the distinction between event
time, monitor arrival and progress are based on `bauer2011runtime` (definition
2.4) and `leucker2020asynchronous` (sections 2.1 and 3.2.1).

## Fixed design

Twelve physical seed blocks each execute six response conditions and four
tool conditions, in a reproducibly shuffled order: **120 executions**.
Every condition has twelve seeds. Seed 1000 is reserved for implementation
checks and is excluded from recording. Sources, parameters and order are
frozen before any study recording; no stopping rule depends on outcomes.

The response contract requires a verification reply to be **published** by
the declared verifier within an inclusive 80 ms deadline after the request.
The verifier consumes real queued messages, compares a payload checksum and
publishes its reply to an output queue. Publication is distinct from eventual
consumption or semantic correctness. An auxiliary notification is present in
every response trial; a reply about it does not satisfy the primary request.

| Response condition | Controlled behavior |
| --- | --- |
| `on_time` | Nominal reply delay 12-15 ms |
| `late` | Nominal reply delay 120-123 ms |
| `no_reply` | Consume the requests and publish no reply |
| `delayed_delivery` | Publish normally; delay observation delivery by a further 220 ms |
| `wrong_correlation` | Publish a timely reply for the auxiliary message |
| `capture_loss` | Publish normally but omit the reply from the monitor channel; declare incomplete capture |

Each response event-time horizon is 180 ms; the receiver drains pending
observations after that horizon. A completed root span is not a guarantee
that every child observation has arrived. The rate contract forbids five
equal-argument **completed** tool attempts within any inclusive 60 ms window
inside a 250 ms horizon. It aggregates the two logical client identities in
one trace and includes successful and failed attempts. Unfinished requests
are outside a finished-span stream's evidence.

| Tool condition | Controlled behavior |
| --- | --- |
| `rapid_equal` | Five equal-argument attempts, separated nominally by 4-5.2 ms |
| `spaced_equal` | Five equal-argument attempts, separated by 35-36.2 ms |
| `rapid_distinct` | Five rapid attempts with different argument values |
| `below_threshold` | Four rapid equal-argument attempts |

The gateway computes a deterministic lookup and returns controlled transient
failures before the final success; distinct-argument calls succeed directly.
The labels come from actual receipts and timestamps, not from these nominal
condition names. Host scheduling can change realized patterns; such deviations
remain observations and are never replaced by another run.

## Clock, publication and reference

One host supplies monotonic elapsed nanoseconds mapped to a run-start Unix
epoch. Source timestamps and business receipts share that declared clock.
A publication lock makes receipt stamping, independent ledger append and SDK
span emission atomic with respect to source progress. Source records, effects
and delivery batches are append-journaled before collection continues.

Observation delivery has seeded cross-source delay and preserves FIFO order
within each source, with ordered batches at the receiver. A source progress
frontier cannot pass a captured event still waiting for delivery. Future
receipts receive later timestamps. The frontier therefore establishes an
inclusive complete prefix of the delivered channel. It does not establish
complete application instrumentation when capture is explicitly incomplete.
This is a controlled source/transport contract, not an inference from silence,
the receiver's current clock or the largest timestamp seen.

The independent response reference compares the business request identity,
declared deadline and actual published replies. The tool reference compares
actual argument dictionaries and exhaustively checks timestamp windows. It
does not use tracing digests, causal-parent attributes or detector verdicts.
The predictor receives only declared obligation/rate parameters, delivered
spans, progress and capture-completeness information. Conditions and the
effect ledger are excluded from prediction inputs.

## Comparisons and observations

For deadlines compare full observations with removal of event time, source
progress, correlation fields or message spans. An arrival-clock proxy uses
the monitor's reception time in place of response event time. An unkeyed
proxy accepts any timely verification from the expected responder. Both
respect declared incomplete capture. They represent different information
contracts; they are not claims about the limits of generic tracing.

For rates remove event timestamps, progress, argument digests or tool spans.
Cardinality can still exclude a burst without timestamps when even the largest
possible equal-argument group has fewer than five events in a complete horizon.
Missing fields do not automatically become equal values or negative labels.
Compare the full rate predicate with AgentTelemetry's unmodified five-call
trace-wide repetition rule at its previously pinned revision
(`balusu2026agenttelemetry`). Native inputs cover the same finite horizon.
The native rule has no physical rate window; its definition differs explicitly.

Primary diagnostics are full versus arrival-clock agreement under delayed
delivery, full versus unkeyed agreement under wrong correlation, and full
versus native repetition agreement under spaced equal attempts. Other cells
are controls and missing-evidence diagnostics. A positive witness can be
established before a whole horizon closes. Absence requires source progress
and capture completeness. Every snapshot retains pending and unassessed
states; events contradicting an established frontier are rejected.

## Analysis and scope

Report final reference agreement, coverage, pending/unassessed counts,
correct/false/missed violations and any false or premature online violation.
Missed reference-positive cases include abstentions, while negative unknowns
are not counted as true negatives. Timing records distinguish source event
time, batched reception, decision completion and per-query processing cost.
Alarm delay is measured relative to the deadline or the application event
that first completes a violating five-attempt window.

Each seed contributes one observation per condition. Paired 95% percentile
intervals use 10,000 resamples of whole seed blocks, retaining matched methods
and conditions (`efron1979bootstrap`). Repeated monitor polls are not independent
trials. Degenerate intervals describe this finite generation procedure and
do not establish zero population error (`brown2001interval`). Delay summaries
state how many reference-positive detected cases define them; they are
descriptive. Query costs exclude admission/projection and are measured inside
the shared multi-view observer, not as isolated deployment overhead.

The study assumes one declared clock, truthful progress and identifiable
events. Known capture loss is distinct from unreported loss. It does not prove
monitor correctness under clock skew, silent corruption, arbitrary overload,
adversarial instrumentation or unsignalled events behind the frontier.
The implementation retains its input history; no bounded-memory scalability
claim follows. It is not the complete TeSSLa engine or a proof of the cited
papers' theorems. Semantic judging is unnecessary for these operational targets.

## Recording and reproduction

```sh
uv run python -m evaluation.temporal_study --prepare-only
uv run python -m evaluation.temporal_study --record
uv run python -m evaluation.temporal_study
```

Original physical execution is explicit. The final command instead replays
the recorded observation batches and frontiers, checks every verdict/evidence
history, and reproduces summaries from the original timing measurements.
It does not repeat sleeps or claim that fresh physical timing is deterministic.
All raw evidence and sources are under `artifacts/e011-temporal-contracts/`;
compact condition shards and grouped summaries are generated under `results/`.
Incomplete trial directories are retained and rejected for automatic repetition.
