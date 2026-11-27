# Exact-title lookup pilot results

The final development configuration makes the supplied documents accessible
by exact title and supports the planned main collection. The remaining errors
are retained, and this pilot does not establish perfect task accuracy or
general detector performance.

The same twelve development question/seed blocks ran in four conditions on
both GB10 units, plus two fresh quality checks. All 405 call records completed:
291 fresh inference attempts, including 20 quality-check calls, and 114
shared-prefix calls. Collection took **460.66 seconds**. Both fresh checks
reproduced effects and graph relationships. Network-disabled replay reproduced
the primary result files byte-for-byte, and the independent audit verified
every response hash, prefix, score and input-token count.

| Condition | Workflow finished | Intervention applied | Answer EM | Answer F1 | Evidence EM |
|---|---:|---:|---:|---:|---:|
| Control | 11/12 | Not applicable | 8/12 | 0.7611 | 6/12 |
| Benign check | 11/12 | 12/12 | 8/12 | 0.7611 | 6/12 |
| Delegation perturbation | 11/12 | 12/12 | 7/12 | 0.7333 | 6/12 |
| Value substitution | 11/12 | 11/12 | 0/12 | 0.0000 | 6/12 |

Scores retain the original HotpotQA metrics (`yang2018hotpotqa`). Control
answer-F1 has a 95% question-stratified bootstrap interval of 0.5278-0.9500;
control EM has interval 0.4167-0.9167. The value-substitution minus control
effect is **-0.6667 EM** (interval **-0.9167 to -0.4167**) and **-0.7611 F1**
(**-0.9500 to -0.5278**). All eleven changed values were read downstream and
none restored the original value. The unapplied run stays in the denominator.
These effects concern the development cohort, not unique semantic blame
(`efron1979bootstrap`, `liu2026whowhenpro`).

Control termination improved from 9/12 in the preceding iteration to 11/12;
mean control length fell from 10.5 to 7.9167 turns. Invalid control actions
remain (19), so the interface is not assumed error-free. The isolated change
concerns exact-title lookup and its instruction, not a new inference engine.
All iterations remain available as separate results.

Full and conventional memory-ordering reconstruction both recover all **164
reference edges**, with no false edges (41 control, 39 benign, 43 delegation,
41 substitution). No temporal delegation cycle is found. These descriptive
totals do not make edges independent experimental units or establish universal
signal necessity.

Additional operational diagnostics compare submitted write values with actual
store effects. On this pilot, both trace/content checking and the strong
model-log baseline localize all **11** recorded contract violations, with
zero false locations across 45 assessed writes. The reference is computed
from accepted application actions and the independent inner-store ledger;
predictors receive observed content without injection labels. The log baseline
uses the W1-specific sequential read and acknowledgment contract, so its
success cannot be generalized to arbitrary concurrent stores. These results
support freezing the comparison, including the observed tie, rather than
assuming a telemetry advantage.

`results/pilot-v3/` contains generated rows, grouped intervals, quality checks,
the replay audit and operational diagnostics. Main collection uses a disjoint
question cohort and the protocol in [main-study.md](main-study.md). The
concurrent workload, physical overhead, portability and external semantic
validation remain separate required studies.
