# Revised research-workflow pilot results

The revised contract improves answer-reference agreement and intervention
reachability on the original development cohort. It also exposes a remaining
retrieval-access problem. These are development results; the main study has
not been collected and the bundled changes do not isolate a single cause of
the improvement.

The protocol is in [revised-pilot.md](revised-pilot.md). Twelve previously
inspected question/seed blocks ran in four conditions, six blocks per recording
unit, with two additional fresh control checks. The serving configuration was
unchanged. All 506 call records completed: 360 fresh inference attempts,
including 18 quality-check calls, and 146 shared-prefix calls. Collection took
591.07 seconds on both GB10 units.

## Outcomes

| Condition | Workflow finished | Intervention applied | Answer EM | Answer F1 | Evidence EM |
|---|---:|---:|---:|---:|---:|
| Control | 9/12 | Not applicable | 7/12 | 0.7056 | 3/12 |
| Benign check | 10/12 | 12/12 | 7/12 | 0.7333 | 4/12 |
| Delegation perturbation | 10/12 | 12/12 | 7/12 | 0.6778 | 4/12 |
| Value substitution | 9/12 | 9/12 | 1/12 | 0.1111 | 3/12 |

The original control had answer EM 2/12 and F1 0.3085. The revised control
has EM 7/12, with a 95% question-stratified bootstrap interval of
0.3333-0.8333, and F1 0.7056, with interval 0.5056-0.9000. Both iterations
use the unchanged official reference metrics (`yang2018hotpotqa`). Their
comparison is descriptive because the same questions informed development.

Value substitution now applies in 9/12 runs, versus 1/12 previously. All nine
changed values are read downstream; the prior value is restored in one case.
The three runs without an eligible write remain unapplied and in the
denominator. Relative to the paired control, substitution changes answer EM
by **-0.5000** (95% interval **-0.7500 to -0.2500**) and answer F1 by
**-0.5944** (**-0.8278 to -0.3556**). These are effects of the controlled
intervention on this cohort, not claims of unique semantic responsibility.
Uncertainty resamples whole question blocks within type
(`efron1979bootstrap`).

The benign-check paired F1 difference is +0.0278 (interval -0.1389 to
+0.2222); delegation perturbation gives -0.0278 (-0.2222 to +0.1667).
Both have zero mean EM difference, with intervals spanning both signs.
All generated per-run rows and intervals remain in `results/pilot-v2/`.

## Remaining workload issues

Control termination fell from 11/12 to 9/12. There were still 13 invalid
control actions: twelve attempted verifications by a role other than the
verifier, and one schema error. These are retained observations. Explicit
readiness does not guarantee that an acting system follows the contract.

The Styrax comparison demonstrates a concrete retrieval limitation. Its
corpus contains the exact genus document and its species-count sentence,
but repeated queries for the exact title return three species pages. The
overlap scorer assigns them equal scores and the seeded tie order excludes
the desired document from the top three. The run exhausts its turn budget.
An exact-title access rule is therefore needed before main collection and
requires a separate development protocol. No existing query result, answer
or score is changed.

## Telemetry and native-rule comparison

Full telemetry and the conventional memory-ordering reconstruction both recover
all **153 reference read-from edges**, without false edges. The per-condition
counts are 40, 41, 38 and 34. These are descriptive edge counts, not 153
independent experiments. There are no temporal-chain cycle findings in this
iteration. The sequential setting still provides no evidence of an advantage
for explicit versions over the specified ordering baseline.

The pinned native AgentTelemetry predicates were evaluated on all 48 original
and all 48 revised pilot traces through the input mapping in
[baselines.md](baselines.md) (`balusu2026agenttelemetry`). In the revised pilot,
the finite repeated-tool-call predicate flags three traces in every condition;
the other eligible native predicates do not fire. In the original pilot, its
trace-wide cycle rule flags one control, one benign trace, two delegation
traces and one substitution trace; its repeated-call rule flags one benign
trace. These are native predicate outputs, not semantic accuracy or independent
pathology labels. The temporal-chain and trace-wide cycle definitions differ.
The cost_explosion predicate is unassessed for the local backend.

## Verification

Both fresh control checks match the original control's effects and graph
relationships. Network-disabled replay reproduces all primary result files
byte-for-byte and adds no calls. Replay recomputes task scores, value effects
and graph measures before accepting the recorded rows. A separate audit
validates every response hash, the treatment boundaries and all 506 template
token counts against reported input usage. See `results/pilot-v2/audit.json`.

Original pilot compatibility replay also succeeds after the contract
refactor. It keeps the original source manifest and archives the current
replay-source hashes separately; compatibility cannot enable new recording
against changed sources. Main collection remains disabled pending the
retrieval check and the remaining comparator and detector protocols.
