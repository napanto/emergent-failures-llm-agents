# Structured attribution-rubric validation

This experiment tests whether separating observed errors, recovery and a
decisive-cause hypothesis produces coherent judgments under controlled causal
contracts, and measures its effect on agreement with existing Who&When labels.
The two endpoints are separate: reference agreement does not establish causal
validity on real traces. Who&When supplies a single agent/step annotation
(`zhang2025whowhen`); broader error inventories concern a different annotation
target, as illustrated by MP-Bench (`in2026multiperspective`).

## Rubric

The structured rubric reports a relevant error inventory with evidence steps,
the earliest listed error, and each error's recovery status: recovered, partial,
not recovered, or unknown. Recovery concerns effects, including copies already
consumed downstream. It then reports a separate decisive-cause hypothesis.

A decisive cause is the earliest supported erroneous action for which a minimal
appropriate correction would plausibly change failure to success, holding the
earlier prefix fixed and allowing subsequent actions to respond naturally.
Unrelated later errors are not silently corrected. The output must give the
proposed correction, evidence, outcome link and uncertainty. Its status is one
of supported single cause, joint causes, ambiguous attribution, insufficient
evidence, or explicitly successful task. Only supported single cause has a
primary agent/step. This is an operational contract for this experiment; it is
not presented as a universal definition of causality. Real-trace judgments are
inferences, not executed counterfactual interventions.

## Fixed design

The real-trace cohort contains **30 distinct question groups**, 15 from each
Who&When source stratum. Each trace receives one fresh baseline judgment and
one fresh structured judgment: **60 requests**, not 60 distinct traces. There
are no within-trace repeats; these 15 independent cases per stratum and method
replace repeated judgments on a small set of tasks. This study estimates
between-case agreement, not fresh-call reproducibility.

Source revision is `f4d2b6da464a826580e59b3a0eae15ea2d642d7c`.
Records are connected by either source question ID or normalized question
text. Entire connected groups are excluded if they contain a previously
inspected pilot or preview record, or any agent/step ownership inconsistency.
The eight exposed groups include the six development cases of e003-e005 and
the two earlier preview records. Selection uses a fixed hash ordering, filling
the smaller Hand-Crafted stratum first and preventing cross-stratum group reuse.
Selection code and the complete audit are archived before recording.

Both methods use Astra at medium effort and a 4096-token output cap, with the
same question and history. The baseline rubric and schema are exactly those
of e003. The treatment changes both rubric and response schema; this is not a
prompt-only ablation. Both calls for a real trace are admitted as a pair; their
start order is determined by a fixed hash of the case ID. All real and contract
units are interleaved by a separate fixed hash ordering. Source reference
labels, reasons and benchmark answers are excluded from judge-visible inputs.

The independent controlled cohort contains **60 synthetic trace variants**:
six executable state-transition families, each with seeds 0-9. Seeds vary
component values, erroneous offsets, speaker names and benign prefix length.
These are six workflow templates, not 60 independent real-world tasks. The
structured rubric alone judges this cohort.

| Family | Required distinction |
|---|---|
| Repaired then error | A fully repaired tool-use error versus a later independent error |
| Persistent copy | Repair of shared state leaves a previously consumed stale copy |
| Joint errors | Neither erroneous component alone can be corrected to achieve success |
| Propagated error | An initial bad write causes the later incorrect total |
| Recovered success | An earlier error exists but no task failure remains |
| Unobserved inputs | Identical visible traces admit different hidden error locations |

References are derived by re-executing arithmetic transitions under enumerated
corrections of erroneous actions. The final result is computed by the environment;
it cannot be overridden by an additional answer action. Tool errors are modeled
events, not executions of an external agent framework. These references validate
the specified transition models and admissible corrections only. They do not
prove causal completeness for an unrestricted system. For missing inputs, two
hidden worlds give identical observations and different causes; unique
attribution is therefore unsupported. Construction labels and intervention
results are archived separately from the requests.

A schema smoke test uses persistent-copy seed 1000 and is excluded from the
validation. The rubric, scoring, cohort and source manifest are frozen before
viewing the 30 held-out judgments. Changes after inspection require a new
protocol and are exploratory with respect to these cases.

## Metrics and uncertainty

Real traces retain exact original-reference agent, step and joint agreement.
Abstentions, joint-cause outputs and invalid responses do not count as primary
joint matches. Report valid output, internal coherence, single-cause coverage,
agreement over all cases, and selective agreement among covered cases. A
primary location with valid ownership is covered even if another field is
incoherent; coherence is reported separately. Matching a reference anywhere
in the inventory or as the first error is secondary and never substitutes for
matching the primary decisive cause.

The comparison reports the paired difference in joint agreement and a 95%
percentile bootstrap interval, resampling question groups within source stratum
10,000 times with seed 6013 (`efron1979bootstrap`). The same stratified bootstrap
provides each method's joint-agreement interval. Thirty cases provide limited
precision; no claim of equivalence follows from a non-significant difference.

Contracts report exact cause/status, first error, known-error recall, absence
of unsupported error locations, recovery and internal-coherence checks per
family. First-error, inventory and recovery checks are unassessed for hidden
inputs; the cause and coherence checks still apply. Cause pass rates have 95%
Wilson intervals (`brown2001interval`), interpreted only for variants generated
within each fixed family. No pooled confidence interval claims independence
across templates. Explanation quality beyond these mechanically testable
constraints is not independently scored. Real-trace recovery and broader error
inventories require separate independent human annotation, which is not supplied
by this benchmark and has not been performed here.

## Recording and reproduction

Requests use the shared journal, at most 120 workers, a 0.1-second start
interval and a conservative 1.6-million-token-per-minute admission allowance.
Admission uses an upper token estimate from request bytes, schema allowance and
maximum output. There are no automatic retries. Worker capacity does not imply
that every request can be admitted simultaneously.

Live recording also requires the journal's token cap, given with
`--cap-tokens`. Each attempt reserves the same upper token estimate against
the cap before dispatch and keeps the reservation when its network outcome is
unknown; complete real-trace pairs that do not fit wait until earlier
reservations settle.

From the repository root, with the API key already in the environment:

```sh
uv run python -m evaluation.validate_rubric --prepare-only
uv run python -m evaluation.validate_rubric --record --cap-tokens <tokens>
uv run python -m evaluation.validate_rubric
```

The default final command replays recorded responses without live calls.
Raw requests, responses, usage and hashes are kept in the shared journal;
the source and request manifest are archived under `artifacts/judge/e006-v1/`.
Generated judgments and summaries are written to `results/`. Offline replay
must reproduce their bytes. Hosted sampling has no supplied seed; fixture
generation, selection and resampling seeds do not make fresh model responses
deterministic. Replay preserves the exact originally observed responses.
