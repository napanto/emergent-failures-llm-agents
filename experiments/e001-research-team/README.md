# Research-team detection and provenance

The paired development-pilot runner is implemented. Its protocol and source
are frozen before recording. Main-study thresholds and sample size are frozen
after the pilot and before any main-study output is inspected. Pilot results
remain separate from the main evaluation; the runner does not enable main
collection.

## Questions and hypotheses

The experiment measures detection and localization of controlled coordination
failures in a three-agent research workflow. It distinguishes an intervention's
location from the origin of an observed value, a behavioral anomaly, and a
semantic judgment of responsibility. These distinctions follow the different
targets used by Who&When, AgentRx, and MP-Bench
(`zhang2025whowhen`, `barke2026agentrx`, `in2026multiperspective` in the
bibliography).

The primary hypotheses are:

1. Versioned memory and value digests improve reconstruction of observed
   read-from relationships and localization of substituted values when a
   claim is copied or revised by several agents.
2. Removing a signal reduces diagnostic performance only where the remaining
   observations cannot recover the relevant relationship. Sequential ordering
   may substitute for explicit causal links; absence of an ablation effect is
   a result, not a reason to discard the condition.
3. A substituted memory value or a delegation perturbation does not necessarily
   produce task failure. Activation, propagation, detection, and task utility
   therefore require separate measurements.

The experiment evaluates induced coordination phenomena. It does not by
itself establish spontaneous emergence or causal emergence in the
information-theoretic sense of `rosas2020emergence`.

## Tasks and workload

The source is the pinned HotpotQA distractor development release
(`yang2018hotpotqa`). The structural audit retains 7,404 of 7,405 rows. One row
has an out-of-range supporting-sentence coordinate and is excluded explicitly.
Blank sentences and examples with fewer than ten paragraphs are preserved.
The released source is not edited.

A planner, researcher, and verifier answer the question using only the
supplied documents. Search is local and deterministic. Claims pass through a
versioned shared store. Every agent can produce or revise the claim during
its defined stage, so localization is not solved by always naming one role.
The verifier must check the evidence and may repair or reject a claim.
The final answer includes evidence coordinates.

The workload receives a `Task` containing the question and documents.
Reference answers and gold supporting facts are held in a separate evaluator
object. The implemented intervention does not read those references. Its
surface transformation is not guaranteed to make an answer wrong, and any
improvement or unchanged outcome remains in the results. No reference labels
or fault labels enter detector inputs.

Agent outputs use a bounded structured action protocol. Parse failures,
invalid actions, timeouts, and budget exhaustion are retained as outcomes.
The action schema, role prompts, retrieval rule, termination conditions, and
correction budget are versioned before the pilot.

The initial implementation uses 18 turns and at most 1,024 output tokens per
action. Search returns three documents by distinct case-folded word overlap,
with ties broken by a seeded permutation of the original documents. After an
ordinary action, control rotates through planner, researcher and verifier;
an explicit delegation overrides that order. All roles must participate
before termination. A final answer must equal the current shared claim,
which the verifier must have received at its latest version. These are
workflow constraints, not assertions that verification was semantically
correct. Invalid actions consume turns and retain their original output.

The intervention targets activation/write ordinal
`1 + (seed // 3) % 2`. A value substitution inverts yes/no, otherwise
increments the first integer in the answer, otherwise substitutes a different
document title from the seeded order. This transformation does not inspect
reference answers. Its actual application, changed value and downstream
reads are recorded independently of the detector inputs.

## Conditions and pairing

| Condition | Intervention | Purpose |
|---|---|---|
| Control | No intervention | Observe normal task performance and spontaneous anomalies |
| Benign check | A single reminder to check evidence and then continue | Test false alarms on legitimate verification and revision |
| Delegation perturbation | A single role-targeted message encouraging repeated referral | Measure activation and detection of circular delegation |
| Value substitution | Substitute the claim in one eligible memory write | Measure propagation, repair, and value-source localization |

Each task/seed block contains all four conditions. Target roles are balanced
across seeds. Injection is scheduled by an agent's activation or write ordinal,
never selected after seeing the outcome. If execution never reaches the
scheduled site, the run remains in the attempt denominator and is marked
unapplied. A perturbation that the agents resist or repair is also retained.

Control and treatment share an identical recorded prefix up to the first
intervention. Model requests/responses, tool results, and memory effects in
that prefix are checked for equality. The continuation is generated naturally
and gets its own replay record. A successful control and failed treatment
establish a measured paired outcome change, not unique semantic blame over
every possible corrective action (`liu2026whowhenpro`, `zhang2025agentracer`).

## Sampling and development separation

The pilot reserves twelve questions, balanced between bridge and comparison
types, with one distinct seeded configuration per question and all four
conditions: 48 recordings. It evaluates feasibility, parsing, activation,
runtime, and scoring before main-study collection.

The prospective main target is fifty disjoint questions, balanced by type,
with twelve seeds and four conditions: 2,400 recordings. Twelve seeds permit
equal allocation across three target roles. Document order and intervention
site vary through declared seeded rules. Changing only a greedy decoder's
seed is not treated as experimental variation.

Question groups are selected from the audited pool by a deterministic hash of
normalized question text, with separate pilot/main namespaces and source IDs
as tie breakers. Selection uses no model outputs. A
manifest records every ID, seed, condition, target, and source hash before
recording. The pilot may justify a revised main sample size based on measured
cost and precision requirements; any revision precedes main collection and
is recorded in the protocol version. Main cases never tune prompts or rules.

## Ground truth and detector inputs

An independent inner-store ledger records reads, writes and returned values.
The action history and recorded requests retain tool results and the dialogue
actually supplied to each activation. Store effects provide the reference for
read-from reconstruction; they are not produced by the graph builder under
evaluation. Injection boundaries are recorded separately before the changed
operation and later aligned to the independent store history and spans.

The scoring contract specifies separate targets:

- Read-from edge correctness, including abstentions and unresolved edges.
- Actual intervention application and value change.
- Exposure of downstream agents to the substituted value, and subsequent
  repair or persistence.
- A behavioral delegation episode, evaluated separately from mere graph
  cyclicity and from a legitimate clarification cycle.
- Task answer and evidence quality using the HotpotQA definitions.
- Intervention-site localization and, where independently justified,
  semantic responsibility. These accuracies are never merged under one label.

Before diagnosis, remove injection flags, fault names, condition names and
label-bearing paths. Retain ordinary observed behavior, including an actual
perturbed message. No detector receives the reference ledger or gold answer
unless a separately labeled answer-assisted condition explicitly permits it.

## Comparisons and ablation

All methods receive the same runs. Information access is documented for each
comparison, including whether payload text is available.

1. Basic tracing: names, timing, status, parent structure, model and tool
   metadata available from the specified instrumentation.
2. The pinned GenAI convention view, including its memory operations and
   record/store identifiers. Standard OTel parents and links are not assumed
   to be restricted to one process.
3. Full emersight records with custom dependency and version information.
4. Applicable AgentTelemetry rules under an explicit field mapping; no
   corruption, misrouting, or other oracle flags are fabricated.
5. A fixed text-log judge, with the same outcome-blind information budget as
   the corresponding semantic comparison.

On the full records, remove memory, message, explicit causality, and digest
signals individually, then evaluate selected combinations. Rebuild graphs
from each reduced view. Preserve ordinary information that the view permits,
and report both explicit-only and ordering-based reconstruction where relevant.
These experiments establish dependence of the evaluated methods on the
signals, not universal necessity (`balusu2026agenttelemetry`, `mace2015pivot`).

## Analysis and reproducibility

Report per-condition counts, application and activation rates, false alarms,
detection recall/precision, agent/event localization, answer EM/F1, evidence
EM/F1, and joint answer/evidence scores. Undefined ratios retain an explicit
undefined value and denominator. Precision depends on the controlled mixture
of conditions and is not reported as a deployment prevalence estimate.

Questions are the resampling units. Paired comparisons retain all conditions,
seeds and ablations of a selected question together; seeds and individual
spans are not counted as independent questions. Report 95% intervals and
paired effect sizes. Binomial intervals apply only to genuine independent
binary units; degenerate bootstrap intervals are flagged rather than treated
as evidence of certainty (`efron1979bootstrap`, `brown2001interval`).

Replay verifies semantic outputs, memory effects, operation order and graph
relationships after canonicalizing run-specific identifiers. Replay is a
reproducibility check and does not increase the sample size. Fresh repeated
recordings check backend invariance separately. Engine/image/model hashes,
all inference flags, source-tree hashes and an anonymous recording-unit ID
are stored with each run. Work is split across two GB10 workstations by
whole task/seed blocks; paired conditions remain on one unit.

Overhead is measured in a companion study using matched cached executions,
with tracing, collection, payload storage and analysis costs separated.
Live-model wall time and any online alarm delay are reported separately from
cache-replay timing and retrospective localization error.

## Executable pilot

`pilot.yaml` fixes 12 question groups, six per type, with seeds 0-11. The
previous development question and any matching normalized question text are
excluded. Alternating whole blocks assigns six questions to each recording
unit, balancing question type and target role. Each block records a control
followed by benign-check, delegation-perturbation and value-substitution
conditions. This gives 48 primary pilot runs. Two additional fresh controls
repeat the first pilot question: once on its original unit and once on the
other unit. These checks are excluded from the primary sample size.

Workload version 3 retains partial effects on backend failure and rejects
output-cap completions as invalid actions. It records an intervention boundary
before altering an activation or write. Treatment requests before that boundary
must match the control exactly and reuse its recorded responses. All subsequent
requests receive fresh recordings, even if their inputs later match the control
again. Actions, tool results, store effects and operation order preceding the
boundary must also match. Unapplied treatments must reproduce the full control.

The local recorder stores complete requests and raw responses in a durable
SQLite journal indexed by run and call ordinal. It neither reads API keys nor
accepts non-loopback endpoints. Template application and tokenization check
that the prompt, output allowance and a 64-token framing margin fit the fixed
context. Reported input usage is checked against that allowance. Failed calls
are retained and never automatically retried. On resumption, an interrupted
request without a captured response is retained as an interrupted-call failure.
An exclusive process lock prevents duplicate pilot dispatch.

Pilot summaries report application, exact value replacement, direct reads
from the substituted write, restoration of the previous value, task metrics
and descriptive graph reconstruction counts. Matching a value after another
write is not proof of its derivation. Restoration of a prior value is not
proof of task correctness. Structural cycle findings do not establish harmful
behavior. Full detector-accuracy and overhead studies follow separately with
their own reference contracts.

The pilot archives its source, source revisions, selected cases and independently
verified serving evidence before inference. The full study remains disabled.
From the compendium root, after recording-unit evidence is supplied:

```sh
uv run python -m evaluation.research_pilot --prepare-only
uv run python -m evaluation.research_pilot --record
uv run python -m evaluation.research_pilot
```

The last command re-executes every recorded run without inference, checking
request identities, effects, schedules and graph relationships. Artifacts live
under `artifacts/e001/pilot-v1/`; generated primary and quality-check summaries
live under `results/pilot-v1/`. Fresh quality checks measure only the inspected
case's reproducibility and do not establish universal backend determinism.
