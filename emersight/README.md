# emersight

Causality-aware observability for multi-agent LLM systems.

`emersight`, sight of emergence, instruments agent frameworks at the three
seams they share, the message bus, the tool gateway and the memory interface,
emits OpenTelemetry spans that carry agent identity, a causal parent and a
compact semantic digest of each payload, and turns the span stream into a
causal interaction graph for temporal delegation checks, claim provenance
and value-change checks over application-defined read/write operations.

It is the instrument of the MSc thesis *Emergent Failures in Multi-Agent LLM
Systems: Prediction, Observability and Correction of Error Propagation*
(University of Pisa, MSc in Computer Science, Artificial Intelligence
curriculum). The systems under observation, the experiments and the thesis
text live in the companion repository
[observing-emergent-behavior](https://github.com/napanto/observing-emergent-behavior);
this repository is the library alone.

Thesis supervisors:

- Patrizio Dazzi: [patrizio.dazzi@unipi.it](mailto:patrizio.dazzi@unipi.it)
- Jacopo Massa: [jacopo.massa@di.unipi.it](mailto:jacopo.massa@di.unipi.it)
- Alessandro Berti: [alessandro.berti@df.unipi.it](mailto:alessandro.berti@df.unipi.it)

## Status

Research prototype with LangGraph and synchronous AG2 Classic adapters,
OpenTelemetry collection, opt-in payload capture, model-response recording,
concurrent seam replay, indexed graph reconstruction and signal-class ablation.
Implemented queries cover temporal delegation chains, claim provenance and
stale accepted-write windows with explicit missing-evidence assessments.
Controlled write substitution and message perturbation support evaluation.

The companion compendium contains recorded research and concurrent task-board
studies, matched overhead and scaling measurements, native framework
conformance checks and separately evaluated semantic judges. Structural
patterns have application-defined meanings; they do not establish unique
semantic responsibility. Finite response-deadline and completed-attempt rate
contracts additionally support online pending and missing-evidence assessments.

## Pipeline

| Stage | Consumes | Produces |
|---|---|---|
| `emersight.model` | nothing | the vocabulary: span kinds (run, turn, message, delegate, verify, plan step, model call, tool execute, memory read, memory write), attributes (agent id and role, causal parent, control transfer, message id and recipient, memory key and version, digests, claim identifiers and digests, injection marker) and the portable span record; an extension of the OpenTelemetry GenAI semantic conventions |
| `emersight.instrument` | a running LangGraph or synchronous AG2 Classic application | those spans, through the OpenTelemetry SDK, so that any backend can ingest them; framework-independent wrappers for model calls, tools and memory, plus native activation/message adapters |
| `emersight.collect` | the span stream | an in-process list or a JSONL file of span records, a tracer provider scoped to one run, readers for stored streams, and an opt-in payload store keyed by digest |
| `emersight.graph` | a span stream | a directed graph of events with containment, control, communication and data edges, resolved through the OpenTelemetry parent, the causal-parent attribute and memory versions, with an ordering-based fallback for streams without causal parents; queries for causes, provenance and the projection onto agents |
| `emersight.detect` | graphs, application-defined read/write windows, or timed spans with declared contracts and source progress | cycle and stale-generation findings, claim-origin queries, conflicting claim versions with their holders and relayers, finite response/rate verdicts and explicit pending/unassessed cases |
| `emersight.inject` | the adapter's hooks | controlled faults marked in the trace: a poisoned write at the memory interface, a prompt perturbation at the message bus; tool faults planned |
| `emersight.replay` | model calls and seam operations | a chat-model interface with a scripted backend and an OpenAI-compatible client, cache-only model-response replay, and a scheduler that records and replays interleaving at instrumented seams |

## Use

Model-response replay issues no new inference request. Application and tool
code still executes, so deterministic behavior and external effects require
their own controls. Reproducing instrumented admissions and completions does
not constrain unobserved operations or make the replay cost-free.

`IncrementalGraph.add` updates explicit relationships as finished spans arrive.
Unseen parents, causes and memory writers remain pending until their referenced
spans arrive. It does not replace an unavailable explicit cause with an ordering
guess. The input contract requires one trace and one write per key/version;
duplicate delivery is idempotent and contradictory identities are rejected.
`snapshot()` creates an independent `CausalGraph` for the existing query API.
Admission and final snapshot costs are distinct, and retained state grows with
the trace rather than using a bounded sliding window.

`MemoryTracer.prepare_write` records an attempt without advancing its version;
`finish_write` closes it as `accepted`, `not_applied` or `unknown`. The LangGraph
store wrapper acknowledges effects after the native batch returns. Exceptions
may follow partial effects, so affected keys lose their writer identity rather
than reverting to a guessed old version. A cancelled await or batch exception
also cannot prove that executor or remote work stopped. Those keys remain
unresolved for that tracer's lifetime: even a later acknowledged write cannot
restore their provenance. The low-level `finish_write(effect="unknown")` also
fences by default when no exception is supplied. Only an explicit
`quiescent=True` assertion after normal completion permits recovery from
order-only ambiguity; it never clears an existing fence. Recovery from a fence
requires a new trace/tracer after external confirmation that previous work has stopped. Preparation failures occur before
the backing call and retain the previous state under the side-effect-free hook
contract. Attempted payloads use the input digest; only acknowledged writes
receive a stored-value digest and positive version.

Native batches execute once, with their original operation order. The wrapper
neither splits nor serializes their internal operations. A same-key read/write
batch leaves those reads' writer identities unknown, even when its sole write
can establish a post-batch version. Repeated same-key writes and overlapping
same-key store calls do not establish an individual write order. Unrelated keys
retain their known provenance. Returned values are preserved. After completed
batches with ambiguous order, a later unambiguous write can restore a known
identity; this recovery does not apply to keys fenced by an exception.
Not-found reads cannot
create positive data-value edges, including after deletion.

`version`, `read` and the `versions` mapping now allow `None` for unknown
provenance; zero retains the initial unobserved-key convention. Omitting
`read(..., observed_version=...)` uses tracked state, while explicitly passing
`None` records uncertainty. Existing successful singleton paths retain integer
versions. The direct `write` shorthand still returns `(value, integer_version)`,
but is a caller-attested successful effect: it cannot observe acceptance by an
external store. It raises when an earlier unresolved effect prevents a known
version. Known versions require all relevant accesses to use wrappers sharing one
`MemoryTracer`, value preservation, and read-after-write consistency: completed
reads/search results must observe the current acknowledged store state. Eventual
or stale cached reads need authoritative per-result backend versions, which this
wrapper does not retrieve. One tracer describes one logical keyspace;
independent stores require disjoint identities or separate
traces/tracers. Write spans cover preparation through batch outcome;
overlapping span durations must not be summed as batch latency.

LangGraph memory paths escape `%` as `%25` and `/` as `%2F` inside each
namespace component and record key before joining components with `/`.
Ordinary keys keep their existing spelling; component/key delimiter collisions
no longer alias different native items. The namespace convention field uses
the same component escaping. Historical recordings retain their original paths
and cannot be disambiguated retroactively from a collided path alone.

Both graph builders ignore explicitly unknown/non-applied writes as data-edge
sources. Unknown read references remain unsupported evidence. Stale-write and
claim-origin queries likewise require accepted effects; an uncertain candidate
cannot alone establish a stale positive or an assessed negative. Legacy streams
without effect metadata retain their original declared acceptance assumption.
This compatibility rule does not retroactively validate old store recordings.

`TemporalMonitor` consumes finished spans as they arrive, using their event
timestamps rather than monitor arrival time. `ResponseObligation` specifies
a responder, correlation target and inclusive deadline. `CompletionRate`
bounds equal-argument completed tool attempts within a finite time window.
The monitor needs a declared common clock and trustworthy source progress
before inferring absence; the receiver's clock is not a substitute for that
completeness guarantee. Signal removal can leave an assessment pending or
unassessed. Low cardinality can still exclude a rate violation without event
timestamps. These contracts do not establish permanent deadlock, infinite
retry or semantic task harm. Their input history is retained in memory.

The optional `ag2` extra pins the Classic API in `ag2==0.14.0`.
`AG2Adapter.create_agent` returns a native `ConversableAgent` subclass that
observes synchronous reply generation and message emission while preserving
native GroupChat execution. Message context carries declared intent and
correlation identity. Emissions do not establish consumption by every
broadcast recipient. Model, tool and shared-store calls use the common
instrumentation seams. The newer AG2 1.x API and asynchronous AG2 calls are
outside this adapter's scope.

`stale_generation` requires explicit `MemoryOperation` windows identifying the
observed reads used by an accepted write. It checks for an intervening
cross-agent write with a different value digest under a common logical clock.
Missing values or clock evidence remain unassessed. The caller supplies the
application operation contract; an agent turn is not automatically a
transaction, and a structural witness does not establish semantic harm.
This targeted check is separate from `run_all`, which needs no selected
operation windows.

```python
from langchain_core.messages import HumanMessage

from emersight.collect import JsonlCollector, Recording
from emersight.instrument import TracedModel, traced_tool
from emersight.instrument.langgraph import LangGraphAdapter
from emersight.replay import Cache, CachedModel, OpenAICompatibleModel

with Recording(JsonlCollector("run.jsonl")) as recording:
    adapter = LangGraphAdapter(recording.tracer, roles={"planner": "planner"})
    model = TracedModel(
        CachedModel(OpenAICompatibleModel("qwen3", base_url), Cache("cache")),
        recording.tracer,
    )
    search = traced_tool(recording.tracer)(search)
    graph.add_node("planner", adapter.node("planner", planner))
    app = graph.compile(store=adapter.store(InMemoryStore()))
    with adapter.run():
        app.invoke({"messages": [HumanMessage(content=task)]})
```

Nodes are ordinary LangGraph node functions. A message's intent (delegation,
verification, reply) is read from the ``kind`` and ``to`` entries of its
``additional_kwargs``, because the framework only routes and does not know
why. The stored stream is then analysed offline, and re-analysed with classes of
signals removed, which is how the ablation is run without repeating a run:

```python
from emersight.detect import claim_origin, run_all
from emersight.graph import CausalGraph
from emersight.model import CONVENTIONAL_FLOOR, without

graph = CausalGraph.from_file("run.jsonl")
findings = run_all(graph)
origin = claim_origin(graph, final_message_span_id, "notes/findings")

floor = CausalGraph(without(graph.spans(), CONVENTIONAL_FLOOR), infer_missing_causes=True)
assert run_all(floor) == []
```

Faults are hook objects handed to the adapter (`before_turn`,
`before_write`); every event they touch is marked in the trace.

Under concurrency, what an agent reads depends on timing, so the model-call
cache alone does not reproduce a run. A `Scheduler` handed to the adapter
and the wrappers admits every operation at a seam (a store batch, a model
call, a tool call), stamps its identity and sequence on the span, and in
replay admits each operation only in the recorded order; memory operations
run inside their admission, so effects happen in that order. The recorded
trace reconstructs the schedule when every executed seam operation emits a
schedule stamp. Several spans from one batch share a single admission; identical
stamps are deduplicated and contradictory stamps are rejected. Internal batch
order remains a backing-store property. Deterministic replay additionally requires
seeded or recorded inputs between seams. A replay that diverges from the record fails,
like a cache miss in replay-only mode.

Spans never carry content, only digests. When the content is needed, for a
judge that classifies a flagged episode or for a reviewer of a run, a
`PayloadStore` passed to the wrappers (`payloads=`) keeps every payload
behind its digest in a directory next to the span stream, and resolves a
span's digests back to text. It is opt-in, and a run recorded without it is
complete for the graph, the detectors and the ablation.

Spans are ordinary OpenTelemetry spans and can be sent to existing tracing
backends. The library supplies framework adapters, relationship reconstruction
and structural queries over declared observations. Standard tracing can carry
equivalent relationship and value evidence; the measured benefit depends on
the application contract and the baseline's actual input fields.

## Repository layout

| Path | Content |
|---|---|
| `src/emersight/` | The library, one subpackage per pipeline stage |
| `tests/` | Test suite |
| `scripts/` | Repository tooling: commit-message policy |

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Framework
adapters are optional extras (`uv sync --extra langgraph`).

    make setup      # environment, git hooks, commit template
    make check      # ruff, mypy --strict, pytest

Conventions for contributions and commit messages are in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Citing

See [`CITATION.cff`](CITATION.cff).

## License

Apache License 2.0, see `LICENSE`.
