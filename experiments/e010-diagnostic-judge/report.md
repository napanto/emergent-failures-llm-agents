# Diagnostic-rubric development results

The revised output contract retains useful candidates despite uncertain
corrective support, but does not improve exact reference agreement in this
development diagnostic. All twelve requests completed. The original rubric
matches five of six reference locations; the diagnostic rubric matches three.
No prompt or scoring change follows inspection of these outputs.

## Design and results

The six question groups are the original e003 development cases, three per
source stratum. Each receives one fresh original-rubric and one fresh
diagnostic-rubric judgment with the same Astra medium configuration and
4,096-token output allowance. This is twelve requests on six previously
inspected tasks, not a held-out evaluation or a repeatability study.

| Measurement | Original rubric | Diagnostic rubric |
|---|---:|---:|
| Parsed outputs | 6/6 | 6/6 |
| Fully consistent outputs | 6/6 | 5/6 |
| Valid ranked-attribution component | 6/6 | 5/6 |
| Valid nonempty attribution coverage | 6/6 | 4/6 |
| Exact best-candidate agent/step matches | 5/6 | 3/6 |
| Agreement among covered cases | 5/6 | 3/4 |
| Supported single-correction assessments | Unassessed | 1/6 |
| Structurally valid MAST component | Unassessed | 6/6 |

The paired best-candidate agreement difference is -33.3 percentage points,
with a descriptive 95% question-stratified bootstrap interval of -50.0 to
0.0 points. There are only six independent, previously inspected question
groups. The interval is not evidence of population-wide performance or of
equivalence. Exact labels follow the unchanged Who&When references
(`zhang2025whowhen`); uncertainty follows the frozen resampling protocol
(`efron1979bootstrap`).

| Development trace | Original exact match | Diagnostic exact match | Diagnostic disposition |
|---|---|---|---|
| Algorithm-Generated/122.json | No | No | Valid candidate; correction ambiguous |
| Algorithm-Generated/80.json | Yes | Yes | Valid candidate; correction ambiguous |
| Algorithm-Generated/81.json | Yes | Yes | Valid candidate; correction ambiguous |
| Hand-Crafted/12.json | Yes | Yes | Valid candidate and single-correction assessment |
| Hand-Crafted/33.json | Yes | No | Abstains from agent attribution of a runtime interruption |
| Hand-Crafted/48.json | Yes | No | Names an agent different from the speaker of its selected step |

## Interpretation

The separation of ranking and correction operates as intended on
Algorithm-Generated/122.json, /80.json and /81.json: a candidate remains
available even though the consequence of a correction is uncertain. That
behavior is not sufficient to establish better agreement or causal validity.

On Hand-Crafted/33.json, the diagnostic output identifies a content-filter
interruption in a ledger-update request but declines to assign an unsupported
agent error. The preserved source annotation still receives an unsuccessful
match. On Hand-Crafted/48.json, the output names Orchestrator at a step whose
recorded speaker differs. The inconsistent error location invalidates that
attribution component; it is not silently repaired using the reference label.
The independently valid MAST component remains available for later annotation.

The runtime cases expose a distinction between the speaker that owns a log
entry, an inferred actor inside a nested runtime report, and an agent assessed
as responsible for the failure. These targets need explicit definitions and
review; they must not be collapsed to improve a score after seeing a result.
Future schema development can couple location choices to actual observation
identities while keeping semantic responsibility as a separate assessment.

The diagnostic first-error and inventory each overlap four of six source
locations; top-three ranked candidates overlap three. These counts remain
different endpoints from best-candidate accuracy. The one supported
single-correction location matches a source location, but single-location
references do not validate a counterfactual. No corrective execution occurred.

All six MAST components are structurally valid. **MAST accuracy is unassessed**:
Who&When provides no independent final-taxonomy references for these judgments.
The semantic truth of recovery, explanations, and taxonomy assignments also
remains unreviewed. Taxonomy classification and attribution are distinct
targets (`cemri2025mast`, `in2026multiperspective`).

## Reproduction

Source and requests were frozen before dispatch. The complete journal snapshot
has 555 calls, including the twelve new requests. Network-disabled replay
reproduces `scores.json`, `judgments.json` and `summary.json` byte-for-byte,
without new requests. Hashes, timings and the replay method are in
`results/replay-verification.json`. The corresponding source/request archive
is `artifacts/judge/e010-development-v1`.

Mean request duration is 23.09 seconds; the maximum is 50.44 seconds. This
sequential diagnostic is not a latency study.

Implementation validation passes 137 tests, including 36 new schema,
component-scoring, grouping, freezing and journal/replay checks. Passing
implementation tests is distinct from the observed negative agreement result.
Further rubric changes must retain these outputs and use fresh evaluation
groups for confirmation.
