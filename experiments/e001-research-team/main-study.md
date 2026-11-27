# Main research-workflow study

The main study measures operational reconstruction, write-contract violation
localization and paired task outcomes using the validated development
configuration. It retains negative outcomes and does not require an infallible
semantic judge. The operational targets differ from unique semantic blame
(`zhang2025whowhen`, `liu2026whowhenpro`).

## Fixed cohort and collection

Fifty unseen question groups are selected from the audited HotpotQA corpus:
25 bridge and 25 comparison questions. All earlier development questions and
matching normalized question texts are excluded. A fixed hash ordering selects
the cohort without looking at answers or execution outcomes. Each question
has twelve seeds and all four conditions: **2,400 primary recordings**.

Whole question/seed blocks remain on one unit. Alternating assignment across
question index and seed gives each question six seeds on each GB10 unit and
balances the overall work. Two additional fresh controls repeat the first
question/seed on its original and alternate units; these are quality checks,
not extra independent questions.

The actor contract is workload version 4 with exact-title lookup: explicit
version-bound verification, visible legal actions, first-eligible-write
substitution, 18 turns and 1024 output tokens per action. Document ordering
varies by seed; inference remains greedy at seed 42 with the pinned one-slot
server configuration. Control responses are shared only before the actual
intervention boundary. Subsequent calls are fresh, and all failures remain
recorded. Source, cohort and serving evidence are frozen before collection.

The fixed size provides 50 independent question groups, not 600 independent
seed blocks or 2,400 independent tasks. As a rough precision reference, a
binary proportion over 50 independent questions has maximum standard error
about 0.071; its normal-approximation 95% half-width is about 0.139. This is
not a power guarantee for paired or clustered endpoints. Actual grouped
intervals determine the reported precision; no collection stopping rule depends
on favorable outcomes (`brown2001interval`, `efron1979bootstrap`).

## Operational targets and input contracts

Read-from relationships use the independent inner-store ledger. Compare the
full metadata graph with the fixed GenAI memory-ordering reconstruction and
the declared signal-removal views. Report true, false and missed edges, with
undefined ratios retained explicitly. The primary method comparison is full
versus GenAI memory ordering; a tie is a result.

The write-contract target is an accepted action whose requested answer/evidence
differs from the value actually written in the independent store ledger.
It does not use an injection flag as its reference and does not establish
semantic correctness of either value. Predictions receive only observed
records and permitted content:

- Trace/content checking compares the observed completion's submitted value
  with the memory-write payload in the same activation.
- The model-log baseline compares an acknowledged write with the shared claim
  supplied to the next activation. It receives no memory spans or versions.
  Rejected proposals are excluded using observable controller feedback.

Both rely on the explicit sequential W1 copy-to-store contract. They do not
claim to solve arbitrary concurrent or transforming-store applications.
Lossless call content comes from the recorded request/response pairs, matched
to observed input/output digests. Journal allocation fields, conditions,
source-response IDs and independent references never enter predictions.
Localization is scored by agent and activation index, consistently across
methods; it is not silently equated with a memory-span ID or text-log step.

The cycle reference is a return to an earlier actor after at least two
consecutive actual delegation transitions, derived from accepted application
actions and the role in each actual call input. It includes repeated
self-handoffs and does not assert harm. Compare the temporal-chain detector
and the native trace-wide predicate, retaining their distinct definitions
(`balusu2026agenttelemetry`). Report all four binary classification counts.

Structural input views remove injection/cache markers and use boundary order
instead of physical elapsed time. Raw timings remain archived. This study
does not treat prefix-replay savings as instrumentation speedup; physical
overhead and timing-related pathology studies are separate experiments.

## Task effects and uncertainty

Task scores retain original answer, evidence and joint EM/F1 definitions
(`yang2018hotpotqa`). Report application, exposure, restoration of the prior
value, turn limits and invalid actions separately. Restoring a prior value
does not prove semantic correctness. Unapplied conditions remain in the
attempt denominator; any conditional analysis must name its conditioning set.

Resampling uses 10,000 draws of whole questions within type. Each selected
question carries all seeds, conditions and methods. Task effects average
paired treatment-minus-control scores over seeds within question, then over
questions. Report 95% percentile intervals and effect sizes. The primary task
contrast is value substitution versus control for answer EM and F1. Other
condition contrasts are secondary descriptive results.

Primary method contrasts report pooled precision/recall differences for full
versus ordering reconstruction and trace/content versus model-log write checks,
with question-cluster bootstrap intervals. Individual rate estimates and the
number of defined resamples accompany those differences. Undefined denominators
and degenerate intervals are not evidence of perfect population performance.
Other method counts are descriptive; no multiplicity-adjusted confirmatory
significance claim is made from the full collection of secondary tables.

Twelve main questions (six per type), seed zero and all four conditions are
reserved by a separate fixed hash for a later text-judge comparison. That
subsample is selected before outcomes. Its judging contract must be calibrated
using development data and frozen before its main labels are inspected. The
local collection runner performs no hosted judging calls.

## Reproduction

```sh
uv run python -m evaluation.research_main --prepare-only
uv run python -m evaluation.research_main --record
uv run python -m evaluation.research_main
```

The final command requires all original recordings and replays without
inference, recomputing effects, graphs, task and operational scores. The
main source bundle and journal live under `artifacts/e001/main-v1/`;
compact per-seed condition tables and grouped summaries are generated under
`results/main-v1/`. Checkpointed runs are resumed without silently repeating
unresolved calls. The main source cannot change during recording.

### Export ordering

The fixed CSV schema preserves the initial recording's column order when
reanalysing JSON-persisted rows. The earlier exporter inherited nested mapping
insertion order, so loading canonical JSON reordered columns while preserving
every field value. The schema correction changes no score, prediction or
recorded result. Actor replay still uses its captured source snapshot.
With the fixed exporter and archived scored rows, reproduce tables separately:

```python
import json
from pathlib import Path
from evaluation.main_analysis import export

source = Path("artifacts/e001/main-v1/runs")
rows = [json.loads(path.read_text()) for path in source.rglob("scored.json")]
export(rows, Path("artifacts/e001/main-reanalysis"))
```
