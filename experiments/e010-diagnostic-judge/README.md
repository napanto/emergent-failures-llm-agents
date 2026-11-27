# Diagnostic attribution and taxonomy assessment

This study separates a best-supported failure-attribution hypothesis from
support for a corrective counterfactual. It independently reports the final
14-code MAST taxonomy. Error identities are distinct from action locations,
so multiple errors at one action can have different recovery states.

## Questions and outputs

The structured e006 rubric reduced primary-location coverage when correction
sufficiency could not be established. The diagnostic rubric tests whether
retaining a ranked candidate independently of corrective support improves
reference agreement without hiding uncertainty. Single-label attribution,
broader error inventories and failure-mode classification are different
targets (`zhang2025whowhen`, `in2026multiperspective`, `cemri2025mast`).

The output has four components:

1. Observed errors with IDs, locations, evidence and recovery/residual effects.
2. Ranked attribution candidates, or an explicit lack of supported candidates.
3. Separate single/joint/ambiguous/unknown corrective support.
4. Each MAST code assessed as present, absent or unknown, with reasons.

The first distinct ranked location is the scored attribution. Inventory and
first-error overlap remain diagnostic counts. Matching a correction's location
to a benchmark label does not validate the correction. Qualitative support
levels are not calibrated probabilities. A successful task retains observed
errors and taxonomy assessments but receives no failure attribution. Unknown
outcome is explicit; conditional candidates do not establish task failure.

## Design

Inputs are the hash-verified Who&When release used by e003-e006. Both methods
receive the same question and full indexed conversation, including original
speaker identities. Neither receives the reference answer, attribution labels,
source path, question-group identity, construction labels, or detector outputs.
The dataset's failed-task sampling contract is stated explicitly. This
experiment compares rubrics, not graph-enriched versus raw-log evidence.

The diagnostic rubric and original all-at-once baseline use Astra medium and
a 4,096-token total output allowance. Each case receives one fresh judgment
per method. Pair order and dispatch order follow fixed hashes. Failed calls,
malformed responses and abstentions remain in the attempt denominator; no
automatic retry or outcome-selected replacement is performed.

The default development cohort is the six original e003 question groups, three
per source stratum: twelve fresh requests. It tests feasibility and descriptive
agreement on already inspected inputs. It does not establish held-out accuracy
or fresh-call repeatability. Repetitions from historical studies are not counted
as additional independent tasks or pooled with fresh single judgments.

The optional held-out cohort is selected deterministically by normalized text
and source question identity, excluding every connected group exposed by
e003-e006, the two initial previews, and inconsistent-label groups. The number
of cases per stratum and study namespace must be fixed before dispatch. A
held-out study should use at least ten independent question groups per source
stratum. Smaller runs must be identified as diagnostics. Inspected held-out
cases become development material for every later rubric revision.

This implementation knows the declared e003-e006 exposure history. Additional
manual inspection or future studies require updating that exclusion contract
before new selection. A new namespace alone does not make reused inputs unseen.

## References and metrics

Who&When's original consistent agent/step labels score best-candidate exact
agreement, agent and step location through an exact pair, coverage, and
conditional agreement. First-error and inventory overlap and top-three
candidate overlap are separate descriptive endpoints. Abstention or invalid
output counts as an unsuccessful primary match. Source labels remain unchanged.

Questions are the resampling units. Paired differences retain both methods
within source strata, with 10,000 bootstrap resamples and seed 20260915. Report
the question count, paired effect and 95% interval; flag degenerate intervals.
Small development-cohort intervals are descriptive, not generalization claims
(`efron1979bootstrap`).

MAST classification is **unassessed in Who&When** because no independent final
MAST labels are supplied. `DiagnosticReference` accepts separately obtained
human/executable/model labels with explicit provenance and taxonomy version.
Missing labels are not negatives, and prediction unknown is not absent.
Per-mode recall counts an unknown prediction on a positive reference as a
miss; coverage, unconditional agreement and conditional agreement are reported
separately. Human and model reference classes cannot be silently pooled.

Component consistency is reported separately. An inconsistent MAST assessment
does not erase a valid attribution, and an attribution-only issue does not
erase valid taxonomy assessments. Ranking and correction references require
a consistent error inventory; first-error order is assessed independently of
ranking. Completely unparsable or schema-invalid bundles remain unsuccessful.

Before a semantic taxonomy evaluation, independently annotate fresh traces
using the final MAST definitions, retain original votes and missing labels,
and freeze adjudication and scoring rules. A model-labelled release measures
agreement with those labels, not independent semantic truth. The changing
definitions in early MAST annotation rounds cannot be pooled by numeric code.
The present implementation is not a replication of MAST's original classifier.

## Recording, freezing and replay

`evaluation.diagnosis_study` archives exact request bodies, source bytes,
selection, evaluator-only references and hashes before any dispatch. The
artifact directory and namespace identify a single immutable study. Changing
the code, selection or requests fails the freeze check. No frozen e003-e006
source, result or scoring file is modified.

Live calls require the existing shared `calibration.sqlite` journal and its
token cap, given with `--cap-tokens`; the runner cannot initialize a second
ledger. It checks that the worst-case tokens of all declared requests fit
under the cap before collection and uses the journal's atomic reservations.
Completed responses are durable. Unresolved attempts are retained and never
silently retried. After collection, a consistent snapshot is created for replay.
The API credential is read only from the process environment.

From the compendium root, supply explicit source/artifact/journal paths:

```sh
uv run python -m evaluation.diagnosis_study \
  --corpus artifacts/sources/whowhen --folder artifacts/judge/e010-development-v1 \
  --namespace e010-development-v1 --cohort development --per-stratum 3 \
  --journal artifacts/judge/calibration.sqlite --prepare-only
```

Replace `--prepare-only` with `--record --cap-tokens <tokens>` to collect the
frozen study. To replay, omit these switches and select that study's
`calls-recorded.sqlite` snapshot.
Replay recomputes and byte-compares scores, judgments and summary; a missing
recording fails. Generated study files remain under the supplied artifact root
until validated results are deliberately copied into this directory's results.

Offline schema/contract/scoring tests use constructed responses and mock
transport. Passing them validates implementation behavior, not model accuracy.
No claim of semantic calibration, benchmark superiority or online detection
follows from those checks.
