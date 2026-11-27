# Native research-workload portability

This conformance study executes the shared research controller through native
LangGraph and native AG2 Classic GroupChat. It uses the twelve question groups
and four conditions from W1 development pilot v3: **48 trajectories per
framework, 96 native executions**. There are twelve assigned workload seeds
per framework/condition cell. Frameworks and conditions reuse question groups.

The response backend is a strict in-memory tape of the original requests and
responses. No inference endpoint is constructed or contacted. Each requested
body must match its recorded counterpart, and every recorded call must be
consumed. Native framework control flow, delivered histories, callbacks,
message emission and store operations actually execute. Existing LangGraph
traces are not relabeled as AG2 observations.

## Fixed contract and targets

The controller, prompts, corpus, exact-title search tool, versioned shared
store, verification requirement and eighteen-turn bound remain fixed. The
shared store is an application backend used in both frameworks; the test
does not assert that AG2 has a built-in versioned memory implementation.
The recorded seam schedule is enforced. AG2 Classic is explicitly pinned
to the published `ag2==0.14.0` conversation API. The newer AG2 1.x API is
outside this study. Native conversation and registered reply mechanisms
follow `wu2023autogen`.

For every execution, check requested inputs, independent application/store
effects, canonical graph topology, graph reconstruction scores and benchmark
task scores against the original recording. Canonical graph comparison
excludes generated identifiers and physical clocks. Exceptions and failed
checks remain per-trajectory outcomes; no successful subset replaces the
fixed grid. Source/configuration changes require a separate study namespace.

Report exact matched/attempted counts per framework and complete question
groups for which all four conditions conform. Wilson 95% intervals use the
twelve question groups as a binomial precision reference (`brown2001interval`),
not the 48 correlated condition trajectories. Those assumptions do not make
this development cohort a representative deployment sample. Matching the
finite recorded contract is evidence of implementation portability; it is
not fresh-model accuracy or a universal equivalence proof.

```sh
uv run python -m evaluation.portability --source-root /path/to/original/compendium
```

Run with networking disabled for the reproduction check. Original input
journals are opened read-only. New native traces, effects and source snapshots
go under `artifacts/e009-portability/`; generated comparisons and summaries
go under `results/`. Repeating the same command recomputes the fixed results
and rejects changed output rather than overwriting it.
