# Research-workflow pilot results

The paired recording and replay machinery works on both recording units,
but the current workload and intervention schedule need revision before
main collection. Only one of twelve scheduled value substitutions reached
its target, and exact control-answer agreement is 2/12. The prospective
2,400-run main grid has not been collected.

## Design and execution

The frozen pilot uses twelve distinct HotpotQA question groups, six bridge
and six comparison, with one declared seed per question and four paired
conditions. Six complete blocks ran on each GB10 workstation. There are
**48 primary runs**, plus **two fresh reproducibility checks** excluded from
the sample size. All conditions retain the same question/seed control prefix
up to the intervention. The complete protocol is in [README.md](README.md)
and `pilot.yaml`.

All 36 treatment prefixes passed checks of requests, responses, actions,
tool results, store effects and operation order. The journal contains 446
call records: 285 fresh inference attempts, including twelve calls in the
two quality runs, and 161 shared-prefix calls. Every call received a usable
completion. Workflow turn limits and invalid actions remain outcomes; they
were not retried or excluded.

The primary runs and quality checks took **389.87 seconds** from the first
recorded request to the last response, using both units concurrently. This
includes the specified prefix sharing and is not a measurement of tracing
overhead. Simple linear scaling of this unchanged design suggests about
5.4 hours of recording for 2,400 primary runs. The needed design changes
require a new timing estimate before that extrapolation becomes a schedule.

## Feasibility and task outcomes

| Condition | Workflow finished | Intervention applied | Invalid actions | Answer EM | Answer F1 | Evidence EM |
|---|---:|---:|---:|---:|---:|---:|
| Control | 11/12 | Not applicable | 13 | 2/12 | 0.3085 | 4/12 |
| Benign check | 11/12 | 12/12 | 13 | 2/12 | 0.3433 | 4/12 |
| Delegation perturbation | 10/12 | 12/12 | 11 | 2/12 | 0.3074 | 4/12 |
| Value substitution | 11/12 | 1/12 | 15 | 2/12 | 0.3085 | 4/12 |

Workflow termination is distinct from answer correctness. Scores use the
original HotpotQA normalization and answer/evidence references
(`yang2018hotpotqa`). The control answer-F1 95% stratified question-bootstrap
interval is **0.1163-0.5355**; control EM has interval **0.0000-0.4167**.
The complete intervals and paired effects are in
`results/pilot-v1/summary.json` (`efron1979bootstrap`).

The paired answer-F1 difference is +0.0349 for the benign check
(95% interval 0.0000-0.0756), -0.0011 for delegation perturbation
(-0.0341 to +0.0372), and zero for value substitution. All paired EM
differences are zero. Degenerate intervals are flagged; they do not prove
equivalence, harmlessness or a zero error probability.

Control outputs reveal answer-format mismatches as well as substantive
reference disagreements. Several answers place complete explanatory
sentences in the short-answer field. The categorical HotpotQA metric gives
zero F1 when a yes/no answer includes additional words. The action history
also contains unsupported `verify` actions and repeated attempts to finish
before the latest claim has been received by the verifier. These observations
motivate a clearer answer contract and explicit termination readiness;
they do not justify changing the recorded answers or reference scores.

The fixed role/ordinal target often does not coincide with an actual write.
Control first writers varied across roles: four planner, four researcher
and three verifier cases; one control produced no claim. Only one scheduled
substitution was applied. Its changed value was read downstream and the
previous value was subsequently restored. Eleven unapplied treatments remain
in the denominator. This does not support a general estimate of poisoning
impact or recovery probability.

## Reconstruction and signal removal

The independent inner-store ledger identifies 96 read-from edges across
the 48 primary runs: 23 in control, 23 in benign check, 24 in delegation
perturbation and 26 in value substitution.

| Observation view | Recovered reference edges | False edges |
|---|---:|---:|
| Full telemetry | 96/96 | 0 |
| GenAI memory fields with ordering reconstruction | 96/96 | 0 |
| Without explicit causality | 96/96 | 0 |
| Without digests | 96/96 | 0 |
| Without messages | 96/96 | 0 |
| Without memory | 0/96 | 0 |
| Basic tracing view | 0/96 | 0 |

These are descriptive edge totals, not 96 independent trials. Precision is
undefined for views predicting no edges. The result supports reconstruction
in this sequential setting and shows no advantage of explicit versions over
the specified memory-ordering baseline. It does not establish universal
necessity or dispensability of a signal (`mace2015pivot`).

The full temporal-chain detector reports one delegation cycle, in a
perturbed run. Removing messages removes that finding; removing explicit
causal links preserves it through inference. A structural finding is not a
human-validated harmful episode. Detector precision/recall over independent
behavioral labels remains a separate study.

## Reproducibility and observation audit

Both fresh quality checks reproduced the selected control's complete effects
and graph relationships: one on its original unit and one on the other unit.
This is evidence for the checked case, not universal fresh-call determinism.
With network connections disabled, all 50 runs replayed and the three
primary/quality result files were reproduced byte-for-byte, without adding
call records. The journal snapshot is
`artifacts/e001/pilot-v1/calls-recorded.sqlite`.

A separate audit recomputes task scores, value effects and graph analyses
from the original records, checks all call-response hashes and the exact
prefix boundary, and verifies agreement with the generated rows. Its output
is `results/pilot-v1/audit.json`.

Prefix replay creates a potential diagnostic shortcut: cached flags and short
physical call durations can identify the experimental boundary. Raw records
retain these facts for auditing. A derived structural-observation view removes
injection/cache markers and replaces timestamps by order-preserving boundary
ranks. Those ranks are not nanoseconds and cannot measure latency. All 48
primary graph analyses are unchanged under this transformation. Future
semantic and structural comparisons use a declared input view; physical timing
and overhead require a separate measurement protocol.

The next development iteration should improve intervention reachability and
the action/answer contract, retaining this pilot unchanged. Main collection
requires the revised workload, comparator inputs and analysis to be frozen
before inspecting new main-study outputs.
