# Workloads

A workload is a multi-agent system under observation: a small, fully
specified application built on one of the instrumented frameworks, used as the
subject of experiments. Bounded workloads permit independent recording of
effects. Injection locations and observed read-from relationships have
operational references; these do not establish unique semantic failure causes.

Workloads:

| Id | Description | Exercises |
|---|---|---|
| W1 research team | Implemented in `research.py`: planner, researcher and verifier answer questions over a fixed document corpus using one search tool and a shared store | Delegation, tool use, verification, independently recorded memory effects |
| W2 software team | Implemented development workload in `software.py`: concurrent workers implement bounded list-processing tasks on a shared board | Stale proposals, lost writes, duplicated work, explicit revalidation |

The W1 action and termination contracts are documented in
`experiments/e001-research-team/README.md`. Task inputs and withheld reference
answers are separate types in `corpus.py`.

The version-four research controller also runs through native AG2 Classic
GroupChat with `framework="ag2"`. Its agents receive native delivered
histories and return replies through the framework. The controller, corpus,
search tool and shared store remain the same, enabling exact recorded-request
comparisons. The pinned target is `ag2==0.14.0`; it is distinct from the
newer AG2 1.x API. Conversation-driven execution and custom reply functions
follow `wu2023autogen`.

The W2 application, controlled interleavings, independent effect references
and current limits are specified in `software.md`.

The revised development contract, selected explicitly with workload version 4,
adds minimal answers, version-bound verification and a first-eligible-write
intervention. Its separate protocol is in
`experiments/e001-research-team/revised-pilot.md`. Version 3 remains available
for strict reproduction of the original pilot.

Acquire or verify the pinned HotpotQA and Who&When inputs from the compendium
root:

```sh
uv run python -m scripts.fetch_corpora
uv run python -m scripts.audit_hotpotqa artifacts/sources/hotpotqa/validation.parquet --output artifacts/sources/hotpotqa/audit.json
```

The acquisition command verifies existing files and rejects replacement with
different content. Raw sources remain under ignored `artifacts/sources/`.
HotpotQA supplies questions and original sentence-level supporting facts
(`yang2018hotpotqa`); Who&When supplies externally annotated execution traces
for separate judge evaluation (`zhang2025whowhen`). They serve different
experimental targets.
